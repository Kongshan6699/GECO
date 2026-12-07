"""Module 2: goal-conditioned signed field weights.

Each field receives a signed score in [-100, 100]. Positive scores mean that
larger values support the goal, negative scores mean the opposite, and scores
near zero mean little or no relation. Repeated rounds are summarized by the
median to reduce variance."""

import json
import time
import re
from typing import List, Dict, Optional
import numpy as np


class GoalWeightGenerator:
    """Estimate signed, goal-conditioned importance for every field."""

    MIN_SCORE = -100.0
    MAX_SCORE = 100.0


    def __init__(self, api_key: str,
                 model: str = "deepseek-flash",
                 temperature: float = 0.0,
                 n_rounds: int = 3,
                 max_retries: int = 3,
                 retry_delay: float = 2.0):
        """Configure the model client and the number of scoring rounds."""
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.n_rounds = max(1, int(n_rounds))
        self.max_retries = max(1, int(max_retries))
        self.retry_delay = retry_delay
        self.cache = {}

        self._init_client()


    def _init_client(self):
        if "gpt" in self.model.lower():
            import openai
            self.client = openai.OpenAI(api_key=self.api_key, timeout=120.0)
            self.provider = "openai"
        elif "deepseek" in self.model.lower():
            import openai
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepseek.com",
                timeout=120.0
            )
            self.provider = "deepseek"
        elif any(t in self.model.lower() for t in ("kimi", "moonshot")):
            import openai
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url="https://api.moonshot.cn/v1",
                timeout=120.0
            )
            self.provider = "moonshot"
        else:
            raise ValueError(f"不支持的模型: {self.model}")


    def _build_system_prompt(self, target_concept: str,
                             dataset_description: Optional[str] = None) -> str:
        context_part = ""
        if dataset_description:
            context_part = f"Context: {dataset_description}\n\n"

        return f"""{context_part}你的任务：判断每个特征与目标「{target_concept}」的相关性方向和强度，为每个特征输出 -100 到 +100 的带符号分数。

【相关性判定规则】
对每个特征，依次回答：「该特征取值较大的样本，是否更可能属于目标群体？」
- 是，且关系直接、强烈        → +60 ~ +100（强正相关）
- 是，但关系间接、较弱        → +15 ~ +55（弱正相关）
- 无法判断或无明显关系        → -10 ~ +10（无关）
- 否，取值大更可能不属于目标  → -15 ~ -55（弱负相关）
- 否，且关系直接、强烈        → -60 ~ -100（强负相关）

【关键规则】
1. 绝对值表示相关性强度，符号表示方向。无关特征必须打接近 0，严禁给无关特征打 50 分以上的"保险分"。
2. 严禁因为"特征可能有间接作用"就把所有特征都打正分。方向不确定时，优先打接近 0，而不是正分。
3. 负相关不等于"不重要"。强负相关特征的绝对值必须大——它在聚类中同样重要，只是方向相反。
4. 每个特征的相关性判断只取决于该特征自身语义与目标的关系，不受列表中其他特征影响。
5. 判断只基于特征语义与目标的关系，不考虑特征间的相互作用。

【输出格式】
严格输出一个 JSON 对象，对象中只有一个键 "feature_scores"，值为数组；数组每个元素对应一个特征，字段为 "feature"、"reasoning"、"score"。
score 为 -100 到 +100 的浮点数，精确到两位小数。
极其重要：数组长度必须与特征数量完全一致，一个不能少，一个不能多。输出前请逐一核对。
不要输出任何 JSON 以外的内容。"""

    def _build_user_prompt(self, feature_names: List[str]) -> str:
        lines = "\n".join(f'{i+1}. "{name}"' for i, name in enumerate(feature_names))
        return f"""请为以下 {len(feature_names)} 个特征逐一判定相关性方向和强度：
{lines}

再次强调：必须输出 {len(feature_names)} 个特征对象，与上方列表一一对应，feature 字段必须与上方名称完全一致，输出前逐一核对。"""


    @staticmethod
    def _match_feature_name(raw_name: str, feature_names: List[str],
                            lower_index: Dict[str, str]) -> Optional[str]:
        
        name = str(raw_name).strip().strip('"').strip("'")
        if name in feature_names:
            return name
        return lower_index.get(name.lower())


    def _parse_json_array(self, content: str) -> List[Dict]:
        
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                arr = obj.get("feature_scores", obj.get("scores"))
                if isinstance(arr, list):
                    return arr
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass

        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, list):
                    return obj
            except json.JSONDecodeError:
                pass

        raise ValueError(f"无法从 LLM 输出解析 feature_scores: {content[:300]}")

    def _raw_call(self, system_prompt: str, user_prompt: str) -> List[Dict]:
        
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(

                    max_tokens=393216,


                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个严格按格式输出JSON的评分专家。只输出一个JSON对象。feature_scores 数组数量必须与用户提供的特征数量完全一致，严禁遗漏任何一项。"},
                        {"role": "user", "content": system_prompt + "\n\n" + user_prompt}
                    ],
                    temperature=self.temperature,
                    response_format={"type": "json_object"}
                )
                content = response.choices[0].message.content
                return self._parse_json_array(content)
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
        raise RuntimeError(
            f"LLM 调用失败（已重试 {self.max_retries} 次）: {last_err}"
        )

    def _index_records(self, records: List[Dict],
                       feature_names: List[str],
                       lower_index: Dict[str, str]) -> Dict[str, Dict]:
        
        per_feature = {}
        for rec in records:
            if not isinstance(rec, dict):
                continue
            if rec.get("feature") is None:
                continue
            matched = self._match_feature_name(rec["feature"], feature_names, lower_index)
            if matched is None:
                continue
            try:
                score = float(rec.get("score"))
            except (TypeError, ValueError):
                continue
            per_feature[matched] = {
                "score": float(np.clip(score, self.MIN_SCORE, self.MAX_SCORE)),
                "reasoning": str(rec.get("reasoning", ""))
            }
        return per_feature

    def _call_llm_once(self, system_prompt: str, user_prompt: str,
                       feature_names: Optional[List[str]] = None,
                       verbose: bool = False) -> Dict[str, Dict]:
        """Send one assessment request and parse the JSON response."""
        if not feature_names:
            records = self._raw_call(system_prompt, user_prompt)
            return {str(r.get("feature", i)): r for i, r in enumerate(records)
                    if isinstance(r, dict)}

        lower_index = {f.lower(): f for f in feature_names}
        per_feature = self._index_records(
            self._raw_call(system_prompt, user_prompt), feature_names, lower_index
        )

        missing = [f for f in feature_names if f not in per_feature]
        if missing:
            if verbose:
                print(f"    ⚠️ 本轮缺失 {len(missing)} 个特征，单独补打: {missing}")
            try:
                supp_prompt = self._build_user_prompt(missing)
                supp = self._index_records(
                    self._raw_call(system_prompt, supp_prompt), feature_names, lower_index
                )
                for f in missing:
                    if f in supp:
                        per_feature[f] = supp[f]
            except RuntimeError:
                if verbose:
                    print("    ⚠️ 补打调用失败，整轮重打兜底...")
                per_feature = self._index_records(
                    self._raw_call(system_prompt, user_prompt), feature_names, lower_index
                )

        still_missing = [f for f in feature_names if f not in per_feature]
        if still_missing:
            raise RuntimeError(
                f"整轮+补打后仍缺失特征 {still_missing}，LLM 持续拒绝输出这些特征"
            )
        return {f: per_feature[f] for f in feature_names}


    def estimate_all_importances(self,
                                 feature_names: List[str],
                                 target_concept: str,
                                 dataset_description: Optional[str] = None,
                                 verbose: bool = True) -> Dict[str, Dict]:
        """Run repeated LLM assessments and aggregate them by median."""
        system_prompt = self._build_system_prompt(target_concept, dataset_description)
        user_prompt = self._build_user_prompt(feature_names)

        cache_key = (f"{self.model}:{target_concept}:{dataset_description}:"
                     f"R{self.n_rounds}:{tuple(feature_names)}:sg1")
        if cache_key in self.cache:
            return self.cache[cache_key]

        if verbose:
            print(f"模块二：{len(feature_names)} 个特征 × {self.n_rounds} 轮批量打分...")

        all_rounds: List[Dict[str, Dict]] = []
        for r in range(self.n_rounds):
            per_feature = self._call_llm_once(
                system_prompt, user_prompt, feature_names, verbose=verbose
            )
            all_rounds.append(per_feature)
            if verbose:
                print(f"  第 {r+1}/{self.n_rounds} 轮完成")

        results = {}
        for name in feature_names:
            scores = [all_rounds[r][name]["score"] for r in range(self.n_rounds)]
            med = float(np.median(scores))
            med_idx = int(np.argmin([abs(s - med) for s in scores]))
            sign = -1 if med < 0.0 else 1
            results[name] = {
                "raw_score": med,
                "strength": round(abs(med), 2),
                "sign": sign,
                "reasoning": all_rounds[med_idx][name]["reasoning"],
                "round_scores": scores,
                "round_reasons": [round_result[name]["reasoning"] for round_result in all_rounds],
                "representative_round": med_idx + 1,
            }
            if verbose:
                print(f"    {name}: raw={results[name]['raw_score']:+.2f} "
                      f"strength={results[name]['strength']:.2f} "
                      f"sign={'+' if sign > 0 else '-'}"
                      f"  (rounds={results[name]['round_scores']})")

        self.cache[cache_key] = results
        return results


    def generate_goal_weights(self,
                              feature_names: List[str],
                              target_concept: str,
                              dataset_description: Optional[str] = None,
                              verbose: bool = True) -> Dict:
        """Return strengths, signs, and per-round evidence for all fields."""
        results = self.estimate_all_importances(
            feature_names, target_concept, dataset_description, verbose=verbose
        )
        weights = np.array([results[f]["strength"] for f in feature_names], dtype=float)
        signs = np.array([results[f]["sign"] for f in feature_names], dtype=int)
        raw_scores = np.array([results[f]["raw_score"] for f in feature_names], dtype=float)

        if verbose:
            n_neg = int(np.sum(signs < 0))
            print(f"\n模块二完成：{len(feature_names)} 个特征，"
                  f"{n_neg} 个负相关，"
                  f"|raw| 范围 [{np.min(np.abs(raw_scores)):.1f}, {np.max(np.abs(raw_scores)):.1f}]")

        return {
            "weights": weights,
            "signs": signs,
            "raw_scores": raw_scores,
            "results": results
        }


def weights_package_to_file_format(goal_id: str,
                                   target_concept: str,
                                   feature_names: List[str],
                                   results: Dict[str, Dict]) -> Dict:
    """Convert an in-memory weight package to the cache file format."""
    per_goal = {}
    for f in feature_names:
        rec = results[f]
        per_goal[f] = {
            "raw": float(rec["raw_score"]),
            "strength": float(rec["strength"]),
            "sign": int(rec["sign"]),
            "reasoning": rec["reasoning"],
            "round_scores": rec["round_scores"],
            "round_reasons": rec["round_reasons"],
            "representative_round": rec["representative_round"],
        }
    return {
        "goals": {goal_id: target_concept},
        "weights": {goal_id: per_goal},
    }


def conversation_history_from_results(feature_names: List[str],
                                      results: Dict[str, Dict]) -> List[Dict]:
    """Convert weight results to the history expected by Module 4."""
    history = []
    for f in feature_names:
        rec = results.get(f, {})
        history.append({
            "feature": f,
            "score": rec.get("raw_score", 0.0),
            "reasoning": rec.get("reasoning", ""),
            "sign": rec.get("sign", 1),
            "raw_score": rec.get("raw_score", 0.0),
        })
    return history
