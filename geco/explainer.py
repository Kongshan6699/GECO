"""Module 4: profile-grounded cohort judgment.

The module projects records onto the goal direction, computes whole-table
percentiles, summarizes each cohort, asks the language model to judge target
status from those profiles, and applies an add-only boundary review. Target
membership is decided from cohort statistics, not from a fixed score cutoff."""

import json
import re
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Union


class ResultExplainer:
    """Judge target cohorts from computed profiles and explain the decision."""

    def __init__(self, api_key: str, model: str = "deepseek-flash", temperature: float = 0.0):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.client = None

    def _ensure_client(self):
        if self.client is not None:
            return
        if not self.api_key:
            raise ValueError("ResultExplainer 需要 api_key 才能调用 LLM")
        import openai
        if "gpt" in self.model.lower():
            self.client = openai.OpenAI(api_key=self.api_key, timeout=120.0)
        elif "deepseek" in self.model.lower():
            self.client = openai.OpenAI(api_key=self.api_key,
                                        base_url="https://api.deepseek.com", timeout=120.0)
        else:
            raise ValueError(f"不支持的模型: {self.model}")


    @staticmethod
    def _extract_feature_names(X, feature_names=None):
        if isinstance(X, pd.DataFrame):
            if feature_names is None:
                feature_names = X.columns.tolist()
            return X.values, feature_names
        X = np.asarray(X)
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        return X, feature_names

    @staticmethod
    def _projection_history(feature_names, conversation_history, preprocessor=None,
                            feature_types=None):
        """Map Module 2 scores to encoded features and effective weights."""
        records = {item['feature']: item for item in (conversation_history or [])
                   if 'feature' in item}
        sources = {encoded: original
                   for original, encoded_names in (getattr(preprocessor, 'onehot_map_', None) or {}).items()
                   for encoded in encoded_names}
        modalities = getattr(preprocessor, 'modality_map_', None) or {}
        raw_types = getattr(preprocessor, 'column_types_', None) or {}
        if feature_types is not None and not isinstance(feature_types, dict):
            if len(feature_types) != len(feature_names):
                raise ValueError('feature_types must align with encoded features')
            feature_types = dict(zip(feature_names, feature_types))
        explicit = feature_types or {}
        aligned = []
        for name in feature_names:
            source = sources.get(name, name)
            if source == name and name not in records and name.endswith('_score') and name[:-6] in records:
                source = name[:-6]
            item = records.get(name, records.get(source))
            if item is None:
                if records:
                    raise ValueError('module2 score missing for encoded feature: ' + name)
                item = {'score': 0.0}
            kind = explicit.get(name, explicit.get(source,
                   modalities.get(name, raw_types.get(source, item.get('feature_type')))))
            if kind is None:

                kind = 'categorical' if name.endswith('_score') else 'numeric'
            kind = str(kind).lower()
            if kind in {'numeric', 'numerical', 'number', 'continuous'}:
                kind = 'numeric'
            elif kind in {'categorical', 'category'}:
                kind = 'categorical'
            elif kind in {'text', 'string'}:
                kind = 'text'
            else:
                raise ValueError('unknown feature type for ' + name + ': ' + kind)
            raw = float(item.get('score', 0.0))
            if not np.isfinite(raw):
                raise ValueError('module2 score must be finite: ' + name)
            aligned.append({**item, 'feature': name, 'source_feature': source,
                            'feature_type': kind, 'module2_score': raw,
                            'score': raw if kind == 'numeric' else abs(raw)})
        return aligned

    @staticmethod
    def _element_scores(X: np.ndarray, feature_names: List[str],
                        conversation_history: Optional[List[Dict]], *,
                        feature_types=None, preprocessor=None) -> np.ndarray:
        """Compute each record goal projection in the standardized space."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(feature_names) or not np.isfinite(X).all():
            raise ValueError('X must be finite standardized data matching feature_names')
        history = ResultExplainer._projection_history(
            feature_names, conversation_history, preprocessor, feature_types)
        weights = np.array([item['score'] for item in history], float)
        return X @ weights

    def _cluster_facts(self, X_display: np.ndarray, labels: np.ndarray,
                       names: List[str], a: np.ndarray) -> List[Dict]:
        """Compute size, feature deviations, percentiles and representatives per cohort."""
        facts = []
        values, ranks, counts = np.unique(a, return_inverse=True, return_counts=True)
        percentiles = None
        if len(values) > 1 and np.isfinite(values).all():

            percentiles = 100.0 * (np.cumsum(counts) - counts / 2) / len(a)
            percentiles = percentiles[ranks]
        for cid in [int(x) for x in sorted(set(labels[labels >= 0]))]:
            idx = np.where(labels == cid)[0]
            sub = X_display[idx]
            n = len(idx)
            numeric, categorical = [], {}
            for j, c in enumerate(names):
                col = X_display[:, j]
                uniq = np.unique(col[~np.isnan(col)]) if np.issubdtype(col.dtype, np.number) \
                    else np.unique(col.astype(str))
                if len(uniq) <= 10:
                    vals, cnt = np.unique(sub[:, j].astype(str), return_counts=True)
                    categorical[c] = {"mode": str(vals[np.argmax(cnt)]),
                                      "mode_ratio": float(cnt.max()) / n}
                else:
                    gm, cm = float(np.mean(col)), float(np.mean(sub[:, j]))
                    sd = float(np.std(col)) or 1.0
                    numeric.append({"feature": c, "cluster_mean": round(cm, 2),
                                    "global_mean": round(gm, 2),
                                    "dev_std": round((cm - gm) / sd, 2)})
            numeric.sort(key=lambda f: -abs(f["dev_std"]))
            reps = [{"row": int(r)} for r in idx[:3]]
            element_dist = None
            if percentiles is not None:
                q25, median, q75 = np.percentile(percentiles[idx], [25, 50, 75])
                element_dist = {"q25": q25, "median": median, "q75": q75}
            facts.append({
                "cluster_id": cid, "size": n, "ratio": n / len(labels),
                "top_features": numeric[:6], "categorical": categorical,
                "representatives": reps,
                "element_dist": element_dist,
            })
        return facts


    @staticmethod
    def _facts_block(p: Dict) -> str:
        lines = [f"簇 {p['cluster_id']}：{p['size']} 个样本（占 {p['ratio']*100:.1f}%）"]
        if p["top_features"]:
            lines.append("  数值画像（均值 vs 全局均值，偏离单位=全局标准差）：")
            for f in p["top_features"]:
                lines.append(f'  - "{f["feature"]}": 簇均值 {f["cluster_mean"]} '
                             f'vs 全局 {f["global_mean"]}（偏离 {f["dev_std"]:+.2f}σ）')
        for c, v in p["categorical"].items():
            lines.append(f'  - 类别 "{c}": 众数 "{v["mode"]}"（{v["mode_ratio"]*100:.1f}%）')
        if p["representatives"]:
            lines.append("  代表样本行号：" + ", ".join(str(r["row"]) for r in p["representatives"]))
        d = p["element_dist"]
        if d is None:
            lines.append("  【样本投影的全库百分位】不可用（投影全相同或含非有限值），请依据画像判读。")
        else:
            lines.append(f"  【样本投影的全库百分位】簇内 25% 分位 P{d['q25']:.1f}，"
                         f"中位 P{d['median']:.1f}，75% 分位 P{d['q75']:.1f}。")
        return "\n".join(lines)

    def _build_prompt(self, target_concept: str, facts: List[Dict],
                      weights_lines: str, dataset_description: str) -> str:
        K = len(facts)
        blocks = "\n\n".join(self._facts_block(p) for p in facts)
        ds = dataset_description or "未提供数据集描述"
        return f"""【数据集描述】
{ds}

【用户目标】
{target_concept}

【目标-特征权重表】（按类型转换后的有效权重）
{weights_lines}

数值特征保留模块二评分正负号；类别/文本特征已由模块一编码为目标贴合分，
高值表示更贴合目标，因此有效权重取模块二评分绝对值，零评分保持零。
解释类别/文本评分列时，以该编码方向和有效权重为准，不得按原评分负号反转。
样本投影使用传入的标准化特征与上述有效权重的乘积之和。

【逐簇事实画像】（以下全部数字为代码统计的真实值，唯一事实来源）
{blocks}

【任务】严格按两步走：
  第①步 判定：逐簇先写 is_target 与 target_basis。target_basis 只写语义判据（点名具体特征与数值论证"这簇人是否就是目标要的那群人"），这一步**禁止想分数、禁止提分数、禁止任何数值门槛**。
  第②步 打分：判据写完后才给 score（0-100 贴合度分），最后给业务解释（explanation）与总体决策（overall_decision）。

【铁律：分数与判定无固定映射】
- is_target 由语义判据决定，不由分数决定。score 55 的簇完全可以是目标簇（贴合但强度中等），score 75 的簇也可以不是目标簇（方向相关但整体不成立）。
- 严禁"分数过线才算目标"的机械思维；也严禁先打分再凭分数反推 is_target。

【两可簇裁决规则】当某簇同时出现风险信号与保护信号（判据两边都有话说）时：
- 仅当该簇是**目标所述行动的主要对象**（该行动主要就是为这类人群设计的，而非他们顺带受益），才判目标簇；
- 若只是"也能从中受益"、或保护信号表明行动对他们不会产生边际效果，判非目标簇。
即"是不是行动的主要对象"是两可簇的唯一裁决标准，"需不需要帮助"不算数。

【评分示例（数据为虚构，仅示范判读方法，不要照抄数值）】
示例1 —— 整体贴合 → 目标簇：
  簇A：200个样本；"月消费额" 簇均值158 vs 全局52（+2.6σ）；"投诉次数"+1.9σ；类别"是否投诉"众数"是"（68%）。
  样本投影的全库百分位：25% 分位 P72.0，中位 P85.0，75% 分位 P94.0。
  → is_target true, target_basis "月消费均值158高于全库52，投诉次数偏高1.9σ，符合需优先跟进的高消费投诉群体"；score 90
示例2 —— 仅头部少数贴合 → 整体不算目标簇：
  簇B：500个样本；"月消费额"+0.2σ、"在网时长"-0.1σ，各特征均无显著偏离；类别混杂（众数占比31%）。
  样本投影的全库百分位：25% 分位 P23.0，中位 P42.0，75% 分位 P76.0。
  → is_target false, target_basis "月消费仅偏高0.2σ，在网时长接近全库水平，画像缺少高消费与投诉并存的证据"；score 35
示例3 —— 明显无关：
  簇C：300个样本；"月消费额"-0.2σ，"投诉次数"-0.3σ。
  样本投影的全库百分位：25% 分位 P8.0，中位 P16.0，75% 分位 P29.0。
  → is_target false, target_basis "月消费和投诉次数分别低于全库均值0.2σ和0.3σ，与目标画像方向不符"；score 8

【簇评分判定规则】
- 画像与目标高度吻合、可直接作为目标簇           → 85 ~ 100
- 主要特征明显指向目标、仅个别样本或维度不符     → 65 ~ 84
- 部分符合目标、画像混杂                         → 40 ~ 64
- 与目标基本无关甚至相反                         → 0 ~ 39

【样本投影百分位的用法】
- P85 表示样本投影在当前全库约第 85 百分位。它只表示库内相对位置，与输出字段 score 没有换算关系。
- 先用具体特征画像判断 is_target，target_basis 只记录画像依据。
- 在 explanation 中可引用百分位分布，说明较高的相对位置在簇内是否普遍。百分位不可用时，使用具体画像。禁止用百分位设定目标簇门槛。

目标簇个数 0..{K} 都合法；是否目标簇只取决于簇与目标的语义贴合度。弃权须在 target_basis 写明理由。

【关键规则】
1. 只依据上方给定事实打分与解释，严禁脑补任何特征、数值或样本。
2. 严禁"保险分"：画像与目标不符就必须低分；模棱两可时倾向打低分而非中庸分。
3. is_target 由你独立判定；target_basis 必须点名具体特征与数值作为依据。
4. 簇名不超过 12 字；explanation 必须引用真实数值。

【输出格式】
严格输出一个 JSON 对象（字段顺序即思考顺序：判定在前，打分在后）：
{{
  "clusters": [
    {{"cluster_id": 1, "name": "...",
      "is_target": true, "target_basis": "...（语义判据，不得出现分数）",
      "score": 87.50, "explanation": "..."}}
  ],
  "overall_decision": {{"decision": "...", "target_clusters": [1],
    "rationale": "...", "actions": ["..."], "risks": ["..."]}}
}}
极其重要：clusters 数组必须恰好 {K} 个，与上方逐簇画像一一对应，输出前逐一核对。"""


    def _call_llm(self, prompt: str, max_retries: int = 3,
                  quiet: bool = False) -> Dict:
        self._ensure_client()
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.client.chat.completions.create(

                    max_tokens=393216,


                    model=self.model, temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}])
                return json.loads(resp.choices[0].message.content)
            except Exception as e:
                last_err = e
                if attempt < max_retries and not quiet:
                    print(f"  模块四调用失败，重试 {attempt}/{max_retries-1}: {e}")
        raise RuntimeError(f"模块四 LLM 调用失败（重试 {max_retries} 次）: {last_err}")

    def _review_borderline_clusters(self, target_concept: str,
                                    dataset_description: str,
                                    facts: List[Dict],
                                    weights_lines: str,
                                    clusters: List[Dict],
                                    original_decision: Optional[Dict]) -> tuple:
        """Revisit unselected cohorts with score at least 60; review may add but never remove."""
        candidates = [c for c in clusters
                      if not c["is_target"] and c["score"] >= 60.0]
        if not candidates:
            return clusters, original_decision

        candidate_ids = {c["cluster_id"] for c in candidates}
        fact_by_id = {p["cluster_id"]: p for p in facts}
        candidate_blocks = []
        for c in candidates:
            candidate_blocks.append(
                self._facts_block(fact_by_id[c["cluster_id"]]) +
                f'\n  初次判定：非目标簇；初次依据：{c["target_basis"]}' +
                f'\n  初次解释：{c["explanation"]}'
            )

        selected = [c["cluster_id"] for c in clusters if c["is_target"]]
        all_initial = "\n".join(
            f'- 簇 {c["cluster_id"]}：{c["name"]}；'
            f'is_target={str(c["is_target"]).lower()}；score={c["score"]:.2f}；'
            f'依据={c["target_basis"]}'
            for c in clusters
        )
        review_prompt = f"""【数据集描述】
{dataset_description or "未提供数据集描述"}

【用户目标】
{target_concept}

【目标-特征有效权重表】
{weights_lines}
数值保留符号；类别/文本目标评分使用绝对值，不能被原评分负号反转。

【第一次判定的完整结果】
{all_initial}

第一次已经选中的目标簇：{selected}

【需要复核的边界簇】
{chr(10).join(candidate_blocks)}

【复核任务】
上述边界簇因第一次得分不低于 60 且尚未入选而进入复核。60 分仅用于触发复核，绝不是入选阈值。
请重新对照用户目标、具体簇画像、目标-特征权重以及已经入选的目标簇，逐个判断该边界簇是否也是目标所述行动的主要对象：
- 只有当该簇整体画像本身符合目标，而不是仅有少数特征相关、仅有少数样本贴合或只是顺带受益时，add_to_target 才能为 true；
- 不得因为进入复核或分数达到 60 就自动加入；
- 不得撤销第一次已经入选的目标簇；
- 只能依据给定事实，严禁使用真实标签或脑补信息。

严格输出一个 JSON 对象：
{{
  "reviews": [
    {{"cluster_id": 3, "add_to_target": true,
      "target_basis": "若加入，给出不含评分或阈值的最终语义依据；若不加入，给出维持原判的依据",
      "explanation": "引用真实画像数值的最终解释"}}
  ],
  "overall_decision": {{"decision": "...", "target_clusters": [...],
    "rationale": "...", "actions": ["..."], "risks": ["..."]}}
}}
reviews 必须与待复核簇一一对应；overall_decision 必须覆盖第一次已入选簇和复核后新增簇。"""

        reviewed_raw = self._call_llm(review_prompt, quiet=True)
        reviews = reviewed_raw.get("reviews")
        if not isinstance(reviews, list):
            raise ValueError("边界簇复核结果缺少 reviews 数组")
        review_by_id = {}
        for item in reviews:
            cid = int(item["cluster_id"])
            if cid not in candidate_ids or cid in review_by_id:
                raise ValueError(f"边界簇复核返回了无效或重复的 cluster_id: {cid}")
            review_by_id[cid] = item
        if set(review_by_id) != candidate_ids:
            raise ValueError("边界簇复核结果未与候选簇一一对应")

        added = []
        for c in clusters:
            item = review_by_id.get(c["cluster_id"])
            if item is not None and bool(item.get("add_to_target", False)):
                c["is_target"] = True
                c["target_basis"] = str(item.get("target_basis", c["target_basis"]))
                c["explanation"] = str(item.get("explanation", c["explanation"]))
                added.append(c["cluster_id"])

        if not added:
            return clusters, original_decision

        final_ids = [c["cluster_id"] for c in clusters if c["is_target"]]
        reviewed_decision = reviewed_raw.get("overall_decision")
        if not isinstance(reviewed_decision, dict):
            reviewed_decision = dict(original_decision or {})
        reviewed_decision["target_clusters"] = final_ids
        return clusters, reviewed_decision

    @staticmethod
    def _validate(obj: Dict, K: int) -> List[Dict]:
        clusters = obj.get("clusters")
        if not isinstance(clusters, list) or len(clusters) != K:
            raise ValueError(f"clusters 数量 {len(clusters) if isinstance(clusters, list) else 'NA'} != {K}")
        out = []
        for c in clusters:
            cid = int(c["cluster_id"])
            score = float(np.clip(float(c["score"]), 0.0, 100.0))
            out.append({
                "cluster_id": cid,
                "name": str(c.get("name", f"簇{cid}"))[:12],
                "score": round(score, 2),
                "is_target": bool(c.get("is_target", False)),
                "target_basis": str(c.get("target_basis", "")),
                "explanation": str(c.get("explanation", "")),
            })
        return out


    def analyze(self, X: Union[np.ndarray, pd.DataFrame],
                labels: np.ndarray,
                target_concept: str,
                feature_names: Optional[List[str]] = None,
                preprocessor=None,
                conversation_history: Optional[List[Dict]] = None,
                dataset_description: Optional[str] = None,
                feature_types=None) -> Dict:
        """Run projection, profiling, LLM judgment, boundary review and output assembly."""
        X_array, feature_names = self._extract_feature_names(X, feature_names)
        labels = np.asarray(labels)
        projection_history = self._projection_history(
            feature_names, conversation_history, preprocessor, feature_types)
        a = self._element_scores(X_array, feature_names, projection_history)
        X_display = preprocessor.inverse_transform(X_array) if preprocessor is not None else X_array

        facts = self._cluster_facts(X_display, labels, feature_names, a)
        weights_lines = "\n".join(
            f'- "{it["feature"]}"（{it["feature_type"]}）：有效权重 {it["score"]:+.2f}'
            f'；模块二原评分 {it["module2_score"]:+.2f}'
            for it in projection_history) or "(无)"
        prompt = self._build_prompt(target_concept, facts, weights_lines,
                                    dataset_description or "")
        raw = self._call_llm(prompt)
        clusters = self._validate(raw, len(facts))


        clusters, decision = self._review_borderline_clusters(
            target_concept=target_concept,
            dataset_description=dataset_description or "",
            facts=facts,
            weights_lines=weights_lines,
            clusters=clusters,
            original_decision=raw.get("overall_decision"),
        )

        names = {c["cluster_id"]: c["name"] for c in clusters}
        scores = {c["cluster_id"]: {"score": c["score"], "reasoning": c["explanation"],
                                    "is_target": c["is_target"],
                                    "target_basis": c["target_basis"]} for c in clusters}
        target = [c["cluster_id"] for c in clusters if c["is_target"]]
        result = {
            "cluster_names": names,
            "cluster_scores": scores,
            "target_clusters": target,
            "clusters": clusters,
            "target_population_size": int(np.isin(labels, target).sum()) if target else 0,
            "explanation": json.dumps(decision, ensure_ascii=False) if decision else "",
        }
        return result

    def explain(self, *args, **kwargs) -> Dict:
        """Alias of analyze() for backward compatibility."""
        return self.analyze(*args, **kwargs)
