"""Module 1: heterogeneous encoding and standardization.

Numeric fields keep their observed values. Categorical and text fields are
mapped to goal-support scores in [0, 100] by the language model, and all
encoded columns are standardized once. Pure numeric data does not call the
language model and does not require an API key."""

import json
import re
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler


class UnifiedPreprocessor:
    """Encode mixed-type tabular data into one standardized numeric matrix."""
    
    def __init__(self, api_key: Optional[str] = None):
        
        self.api_key = api_key
        self.dataset_description_ = ""
        self.scaler = StandardScaler()
        

        self.X_encoded_ = None
        self.X_zscore_ = None
        self.feature_names_ = None
        self.modality_map_ = None
        self.onehot_map_ = None
        self.column_types_ = None
        self.is_fitted = False
        


        self._score_cache = {}
        

        self._client = None
        if api_key:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=300.0)
        

        self._BATCH_SIZE = 1000
        self._ANCHOR_SIZE = 100
    

    
    def _build_score_prompt(self, reviews, goal, feature_name, anchor_block=None, batch_info=""):
        
        new_block = "\n".join(
            f"[{i}] {str(r)}"
            for i, r in enumerate(reviews, 1)
        )
        priority = f"""【最高优先级：输出完整性与一一对应。】
本批有{len(reviews)}条待评分文本，必须恰好返回{len(reviews)}项，每项携带输入编号。
返回前核对编号1至{len(reviews)}全部出现且仅出现一次，锚点不得计入。
发现错误先修正，只输出最终JSON。
"""
        base = f"""{priority}
你是一位专业的文本分析专家。

【数据集描述】
{self.dataset_description_ or "未提供数据集描述"}

【任务】
目标：{goal}
分析字段：{feature_name}

请对以下每条文本打分（0-100分），衡量该文本在多大程度上支持上述目标。
⚠️ 注意：下方每条文本均来自"{feature_name}"这一字段，解读时必须结合该字段的语义语境。同一句话在不同字段下含义可能完全不同（如"偶尔"在购买频率 vs 退货频率）。


评分标准：
- 90-100分：文本明确、强烈地支持目标
- 70-89分：  文本较为支持目标
- 50-69分：  中性，与目标关系不明确
- 30-49分：  文本不太支持目标，甚至轻微反对
- 0-29分：   文本明确反对目标，或表达相反含义

要求：
1. 结合"目标"和"字段"的语义关系理解
2. 每条文本的契合度判断只取决于该文本自身内容，不受同批次其他文本干扰
3. 同时有正负时，看哪个更具体、更强烈
4. 不确定时，优先靠近50分，不要极端

只输出JSON，scores按输入编号递增排列，每项包含id和score。
格式示例（仅说明结构，实际返回本批全部项）：{{"scores": [{{"id": 1, "score": 85}}]}}
"""
        if anchor_block is None:
            return base + f"""
【{feature_name}字段的文本】
{new_block}
{priority}
"""
        return base + f"""
【已验证的锚点样本（评分尺度参考）】
以下样本已预先按"支持目标程度"打分，请严格参照：
{anchor_block}

【新任务 {batch_info}】
请对照上述锚点尺度，对以下 {len(reviews)} 条新文本打分。
⚠️ 评分刻度以锚点为基准：锚点中的高分/低分定义了该目标下的尺度边界。
你的任务：先独立分析每条新文本的内容契合度，再将这个判断映射到锚点定义的刻度上。
严禁脱离锚点尺度自行发挥。

【{feature_name}字段的新文本】
{new_block}
{priority}
"""

    def _call_api_scores(self, prompt, max_retries=3):
        
        if self._client is None:
            raise ValueError("未提供 API Key，无法进行 LLM 打分")
        for attempt in range(max_retries):
            try:
                response = self._client.chat.completions.create(

                    max_tokens=393216,


                    model="deepseek-flash",
                    messages=[
                        {"role": "system", "content": "最高优先级：输出完整性与一一对应。按用户给出的本批数量返回全部编号，每项包含id和score，锚点不得计入；发现错误先修正，只输出最终JSON对象。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content
                data = json.loads(raw)
                scores = data.get("scores", data.get("Scores"))
                if scores is None:
                    raise ValueError("API 返回中缺少 'scores' 字段")

                return [item["score"] for item in sorted(scores, key=lambda item: item["id"])]
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 0.5 * (attempt + 1)
                    print(f"  ⚠️ API调用失败({type(e).__name__})，{wait}s后重试...")
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"API调用失败（已重试{max_retries}次）: {e}")

    def _batch_score_text(self, texts, target_concept, column_name):
        
        n = len(texts)
        if n <= self._BATCH_SIZE:
            prompt = self._build_score_prompt(texts, target_concept, column_name)
            scores = self._call_api_scores(prompt)
            if len(scores) < n:
                raise RuntimeError(
                    f"API返回分数数量不足: 请求{n}个, 返回{len(scores)}个"
                )
            return scores[:n]
        

        interval = n // self._ANCHOR_SIZE
        anchor_indices_1based = [(i + 1) * interval for i in range(self._ANCHOR_SIZE)]
        anchor_texts = [texts[i - 1] for i in anchor_indices_1based]
        
        prompt = self._build_score_prompt(anchor_texts, target_concept, column_name)
        anchor_scores = self._call_api_scores(prompt)
        if len(anchor_scores) < self._ANCHOR_SIZE:
            raise RuntimeError(
                f"锚点打分数量不足: 请求{self._ANCHOR_SIZE}个, 返回{len(anchor_scores)}个"
            )
        anchor_scores = anchor_scores[:self._ANCHOR_SIZE]
        

        anchor_cache = {idx: score for idx, score in zip(anchor_indices_1based, anchor_scores)}
        

        content_cache = {t: s for t, s in zip(anchor_texts, anchor_scores)}
        

        anchor_block = "\n".join(
            f"[{i+1}] {t} → {s}分"
            for i, (t, s) in enumerate(zip(anchor_texts, anchor_scores))
        )
        

        total_batches = (n + self._BATCH_SIZE - 1) // self._BATCH_SIZE
        full_scores = [0.0] * n
        
        for batch_idx in range(total_batches):
            start = batch_idx * self._BATCH_SIZE
            end = min(start + self._BATCH_SIZE, n)
            batch_texts = texts[start:end]
            batch_indices_1based = list(range(start + 1, end + 1))
            

            non_anchor_texts = []
            non_anchor_local_idx = []
            
            for local_idx, idx_1based in enumerate(batch_indices_1based):
                text = batch_texts[local_idx]
                if idx_1based in anchor_cache:
                    full_scores[idx_1based - 1] = anchor_cache[idx_1based]
                elif text in content_cache:
                    full_scores[idx_1based - 1] = content_cache[text]
                else:
                    non_anchor_texts.append(text)
                    non_anchor_local_idx.append(local_idx)
            
            if not non_anchor_texts:
                print(f"  第{batch_idx+1}/{total_batches}批: 全是锚点，跳过")
                continue
            
            prompt = self._build_score_prompt(
                non_anchor_texts, target_concept, column_name,
                anchor_block=anchor_block,
                batch_info=f"（第{batch_idx+1}/{total_batches}批）"
            )
            
            print(f"  第{batch_idx+1}/{total_batches}批: {len(non_anchor_texts)}条需打分（{len(batch_texts)-len(non_anchor_texts)}条缓存命中）", end=" ", flush=True)
            t0 = time.time()
            scores = self._call_api_scores(prompt)
            elapsed = time.time() - t0
            

            if len(scores) != len(non_anchor_texts):
                raise RuntimeError(
                    f"API返回分数数量不匹配: 请求{len(non_anchor_texts)}个, 返回{len(scores)}个"
                )
            
            print(f"✅ {len(scores)}个 | {elapsed:.1f}s")
            

            for local_idx, score in zip(non_anchor_local_idx, scores):
                idx_1based = batch_indices_1based[local_idx]
                full_scores[idx_1based - 1] = score
                content_cache[batch_texts[local_idx]] = score
            
            if batch_idx < total_batches - 1:
                time.sleep(0.5)
        
        return full_scores


    
    def _target_aware_score(self, items, target_concept, column_name=None, desc="项目", column_type=None, max_retries=10):
        
        if not self.api_key:
            raise ValueError("未提供 API Key，无法进行 LLM 目标感知打分")
        


        cache_key = (self.dataset_description_, target_concept, column_name)
        cached_scores = {}
        uncached_items = []
        
        for item in items:
            key = (cache_key, item)
            if key in self._score_cache:
                cached_scores[item] = self._score_cache[key]
            else:
                uncached_items.append(item)
        

        if not uncached_items:
            return cached_scores
        

        client = self._client
        
        items_str = "\n".join([f"- {item}" for item in uncached_items])
        
        column_ctx = f"特征列：{column_name}\n" if column_name else ""


        if column_type == 'categorical':
            value_type_guide = (
                "【值类型说明】你面对的是一组短标签/枚举值（如\"经常\"\"偶尔\"）。"
                "请直接根据标签本身的语义含义进行打分，无需分析上下文。"
            )
            scoring_guide = (
                "- 语义相近的标签可给相近分数（如\"偶尔\"与\"有时\"），语义对立的标签必须拉开差距（如\"经常\"与\"从不\"）\n"
                "- 严禁所有标签集中在同一区间（如全部70-80分）"
            )
        elif column_type == 'text':
            value_type_guide = (
                "【值类型说明】你面对的是一组自然语言文本（如用户评论、描述句子）。"
                "请分析每条文本的主题、情感倾向和关键信息，再据此打分。"
            )
            scoring_guide = (
                "- 主题/情感倾向相近的文本可给相近分数，主题/情感倾向对立的文本必须拉开差距\n"
                "- 严禁所有文本集中在同一区间（如全部70-80分）"
            )
        else:
            value_type_guide = ""
            scoring_guide = (
                "- 语义相近的项可给相近分数，语义显著不同的项必须在分数上拉开差距\n"
                "- 严禁所有项集中在同一区间（如全部70-80分）"
            )

        prompt = f'''【数据集描述】
{self.dataset_description_ or "未提供数据集描述"}

{column_ctx}{value_type_guide}
请对以下{desc}按"{target_concept}"的契合程度打分（0-100）。

目标：{target_concept}

{desc}列表（共{len(uncached_items)}项）：
{items_str}

【第一步：方向判定】（必须先完成）
该特征列是"{column_name or desc}"，目标为"{target_concept}"。
请判断：该特征的值越大/越频繁/越正面，通常意味着越契合目标，还是越不契合目标？
明确判定方向后再进行下一步打分。

【第二步：逐项打分】
评分规则：
- 100分 = 最契合目标
- 0分 = 最不契合目标
- 中间状态按程度递减，必须体现出明显差异
{scoring_guide}
- 若某项语义缺失/无关/无法判断，给0分或极低分（≤10分）

【第三步：输出格式】
请只输出以下 JSON，严禁输出 markdown 代码块（如 ```json），严禁输出任何解释文字。
输出的 scores 数组必须严格对应上方列表的先后顺序：
第1个分数 = 第1个项的分数，第2个分数 = 第2个项的分数，以此类推。

{{"scores": [85.0, 60.0, ...], "reasoning": "一句话总结打分依据"}}'''

        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(

                    max_tokens=393216,


                    model="deepseek-flash",
                    messages=[
                        {"role": "system", "content": "你是一个严格按格式输出JSON的评分专家。只输出一个JSON对象，严禁输出任何解释文字。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content or ""
                content = content.strip().replace("```json", "").replace("```", "").strip()
                
                if not content:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                
                try:
                    data = json.loads(content)
                    scores_list = data.get("scores", [])
                    if len(scores_list) < len(uncached_items):
                        raise ValueError(
                            f"API返回分数数量不足: 请求{len(uncached_items)}个, 返回{len(scores_list)}个"
                        )

                    for i, item in enumerate(uncached_items):
                        score = float(scores_list[i])
                        self._score_cache[(cache_key, item)] = score
                        cached_scores[item] = score
                    return cached_scores
                except (json.JSONDecodeError, ValueError):
                    match = re.search(r'\{.*\}', content, re.DOTALL)
                    if match:
                        try:
                            data = json.loads(match.group())
                            scores_list = data.get("scores", [])
                            if len(scores_list) < len(uncached_items):
                                raise ValueError(
                                    f"API返回分数数量不足: 请求{len(uncached_items)}个, 返回{len(scores_list)}个"
                                )
                            for i, item in enumerate(uncached_items):
                                score = float(scores_list[i])
                                self._score_cache[(cache_key, item)] = score
                                cached_scores[item] = score
                            return cached_scores
                        except:
                            pass
                    if attempt < max_retries - 1:
                        time.sleep(0.5 * (attempt + 1))
                    else:
                        break
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(0.5 * (attempt + 1))
                else:
                    break
        


        raise RuntimeError(
            f"LLM 打分完全失败（列 '{column_name}', 目标 '{target_concept}', "
            f"{len(uncached_items)} 个未缓存项）。"
            f"已重试 {max_retries} 次，请检查 API Key、网络连接和模型可用性。"
        )
    
    def _encode_numeric(self, df: pd.DataFrame, cols: List[str]) -> Tuple[np.ndarray, List[str]]:
        
        X = df[cols].values.astype(float)
        
        for j in range(X.shape[1]):
            col_data = X[:, j]
            

            mask = np.isnan(col_data)
            if mask.all():
                raise ValueError(
                    f"数值列 '{cols[j]}' 全部为缺失值，无法处理。"
                    f"请检查数据源或手动指定该列类型。"
                )
            if mask.any():
                col_data[mask] = np.nanmedian(col_data)
            
            X[:, j] = col_data
        
        return X, cols
    
    @staticmethod
    def _valid_encoding_values(series: pd.Series):
        
        text = series.astype('string')
        valid = (text.notna() & text.str.strip().ne('')).fillna(False).to_numpy(dtype=bool)
        if not valid.any():
            raise ValueError(f"列 '{series.name}' 全部为缺失值，无法计算编码中位数")
        return valid, text.iloc[np.flatnonzero(valid)].astype(str)

    @staticmethod
    def _restore_encoded_missing(valid, scores, column_name):
        
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (int(valid.sum()),) or not np.isfinite(scores).all():
            raise ValueError(f"列 '{column_name}' 的有效样本编码数量错误或含非有限分数")
        result = np.full(len(valid), float(np.median(scores)))
        result[valid] = scores
        return result.reshape(-1, 1)

    def _encode_categorical(self, df: pd.DataFrame, cols: List[str], 
                            target_concept: str) -> Tuple[List[np.ndarray], List[str], Dict[str, List[str]]]:
        
        components = []
        feature_names = []
        onehot_map = {}
        
        for col in cols:
            valid, values = self._valid_encoding_values(df[col])
            unique_vals = values.unique().tolist()
            n_unique = len(unique_vals)
            
            scores = self._target_aware_score(unique_vals, target_concept, column_name=col, desc=f"类别列 '{col}'", column_type='categorical')
            
            mapped = values.map(scores).to_numpy(dtype=float)
            X_col = self._restore_encoded_missing(valid, mapped, col)
            fname = f"{col}_score"
            components.append(X_col)
            feature_names.append(fname)
            onehot_map[col] = [fname]
            score_range = f"{min(scores.values()):.1f}-{max(scores.values()):.1f}" if scores else "N/A"
            print(f"  [编码] '{col}' → 目标感知分数 (范围 {score_range}, {n_unique}个唯一值)")
        
        return components, feature_names, onehot_map
    
    def _encode_text(self, df: pd.DataFrame, cols: List[str],
                     target_concept: str) -> Tuple[List[np.ndarray], List[str], Dict[str, List[str]]]:
        
        components = []
        feature_names = []
        onehot_map = {}
        
        for col in cols:
            valid, values = self._valid_encoding_values(df[col])
            texts = values.tolist()
            n = len(texts)
            
            print(f"  [编码] '{col}' → 批量文本打分 ({n}条)")
            scores = self._batch_score_text(texts, target_concept, col)
            
            X_col = self._restore_encoded_missing(valid, scores, col)
            fname = f"{col}_score"
            components.append(X_col)
            feature_names.append(fname)
            onehot_map[col] = [fname]
            print(f"  [编码] '{col}' → 分数范围 {min(scores):.1f}-{max(scores):.1f}")
        
        return components, feature_names, onehot_map
    

    
    def fit_transform(self, df: pd.DataFrame,
                      column_types: Optional[Dict[str, str]] = None,
                      target_concept: Optional[str] = None,
                      dataset_description: Optional[str] = None) -> np.ndarray:
        """Fit the encoder on a DataFrame and return the standardized matrix."""
        self.dataset_description_ = dataset_description or ""
        print(f"\n[统一预处理] 输入: {df.shape[0]} 样本 × {df.shape[1]} 列")
        

        if column_types is None:
            column_types = self._infer_column_types(df)
        self.column_types_ = column_types
        print(f"  列类型: {column_types}")
        

        numeric_cols = [c for c, t in column_types.items() if t == 'numeric']
        categorical_cols = [c for c, t in column_types.items() if t == 'categorical']
        text_cols = [c for c, t in column_types.items() if t == 'text']


        if (categorical_cols or text_cols):
            if not self.api_key:
                raise ValueError("存在类别/文本列，必须提供 API Key 进行 LLM 目标感知打分")
            if not target_concept:
                raise ValueError("存在类别/文本列，必须提供 target_concept 用于 LLM 打分")
        

        components = []
        feature_names = []
        modality_map = {}
        onehot_map = {}
        

        if numeric_cols:
            X_num, names = self._encode_numeric(df, numeric_cols)
            components.append(X_num)
            feature_names.extend(names)
            for c in numeric_cols:
                modality_map[c] = 'numeric'
                onehot_map[c] = [c]
            print(f"  数值: {len(numeric_cols)}列 → 保留原始值")
        

        if categorical_cols:
            print(f"  类别: {len(categorical_cols)}列")
            comps, names, cmap = self._encode_categorical(df, categorical_cols, target_concept)
            components.extend(comps)
            feature_names.extend(names)
            onehot_map.update(cmap)
            for n in names:
                modality_map[n] = 'categorical'
        

        if text_cols:
            print(f"  文本: {len(text_cols)}列")
            comps, names, tmap = self._encode_text(df, text_cols, target_concept)
            components.extend(comps)
            feature_names.extend(names)
            onehot_map.update(tmap)
            for n in names:
                modality_map[n] = 'text'
        

        if not components:
            print("  ⚠️ 没有可编码的列，返回空矩阵")
            self.X_encoded_ = np.empty((df.shape[0], 0))
            self.X_zscore_ = np.empty((df.shape[0], 0))
            self.feature_names_ = []
            self.modality_map_ = modality_map
            self.onehot_map_ = onehot_map
            self.is_fitted = True
            return self.X_zscore_
        

        X_encoded = np.hstack(components)
        self.X_encoded_ = X_encoded
        self.feature_names_ = feature_names
        self.modality_map_ = modality_map
        self.onehot_map_ = onehot_map
        print(f"  编码后: {X_encoded.shape}")
        

        X_zscore = self.scaler.fit_transform(X_encoded)
        self.X_zscore_ = X_zscore
        self.is_fitted = True
        print(f"  统一标准化后: {X_zscore.shape} (均值≈0, 标准差≈1)")
        
        return X_zscore
    
    def inverse_transform(self, X_zscore: np.ndarray) -> np.ndarray:
        """Map a standardized matrix back to the encoded space."""
        if not self.is_fitted:
            raise ValueError("请先调用 fit_transform()")
        return self.scaler.inverse_transform(X_zscore)
    
    def save(self, prefix: str = "preprocessed"):
        """Persist the fitted encoder and its column metadata to a directory."""
        if not self.is_fitted:
            raise ValueError("请先调用 fit_transform()")
        
        np.save(f"{prefix}_zscore.npy", self.X_zscore_)
        np.save(f"{prefix}_encoded.npy", self.X_encoded_)
        
        with open(f"{prefix}_features.txt", "w", encoding="utf-8") as f:
            for name in self.feature_names_:
                f.write(name + "\n")
        
        meta = {
            "n_samples": int(self.X_zscore_.shape[0]),
            "n_features": int(self.X_zscore_.shape[1]),
            "feature_names": self.feature_names_,
            "column_types": self.column_types_,
            "modality_map": self.modality_map_,
            "onehot_map": self.onehot_map_,
        }
        with open(f"{prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        
        print(f"\n[保存完成]")
        print(f"  {prefix}_zscore.npy    : 编码+标准化矩阵 {self.X_zscore_.shape}")
        print(f"  {prefix}_encoded.npy   : 编码后矩阵 {self.X_encoded_.shape}")
        print(f"  {prefix}_features.txt  : 特征名列表 ({len(self.feature_names_)} 个)")
        print(f"  {prefix}_meta.json     : 元数据")
    
    @staticmethod
    def load(prefix: str = "preprocessed") -> Tuple[np.ndarray, List[str], Dict]:
        """Load a fitted encoder from a directory written by save()."""
        X = np.load(f"{prefix}_zscore.npy")
        with open(f"{prefix}_features.txt", "r", encoding="utf-8") as f:
            feature_names = [line.strip() for line in f]
        with open(f"{prefix}_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return X, feature_names, meta
    

    
    def _infer_column_types(self, df: pd.DataFrame) -> Dict[str, str]:
        """Infer numeric, categorical or text for each column."""

        column_types = {}
        for col in df.columns:
            series = df[col]
            dtype = series.dtype
            if len(df) == 0:
                column_types[col] = 'numeric'
                continue
            if (pd.api.types.is_bool_dtype(dtype)
                    or isinstance(dtype, pd.CategoricalDtype)):
                column_types[col] = 'categorical'
                continue
            if pd.api.types.is_numeric_dtype(dtype):
                column_types[col] = 'numeric'
                continue


            values = series.dropna().astype(str).str.strip()
            values = values[values.ne('')]
            if values.empty:
                column_types[col] = 'categorical'
                continue
            unique = values.drop_duplicates()
            n_unique = len(unique)
            unique_ratio = n_unique / len(values)
            lengths = unique.str.len()
            tokens = unique.str.split().str.len()
            length90 = float(lengths.quantile(0.9))
            tokens90 = float(tokens.quantile(0.9))
            prose_fraction = float(unique.str.contains(
                r'[\r\n]|[.!?。！？](?:\s|$)', regex=True
            ).mean())


            short_enum = (length90 <= 80 and tokens90 <= 12
                          and prose_fraction < 0.3)
            repeated_enum = (n_unique <= 100 and unique_ratio <= 0.2
                             and length90 <= 120 and tokens90 <= 16
                             and prose_fraction < 0.3)
            if (n_unique <= 20 and short_enum) or repeated_enum:
                column_types[col] = 'categorical'
            else:
                column_types[col] = 'text'
        return column_types


def geometric_normalize(weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize nonnegative weights by their geometric mean; zeros stay zero."""
    values = np.array(list(weights.values()))
    values = np.maximum(values, 1e-10)
    geom_mean = np.exp(np.mean(np.log(values)))
    normalized = values / geom_mean
    return {k: float(v) for k, v in zip(weights.keys(), normalized)}


def map_weights_to_features(raw_weights: Dict[str, float], 
                             onehot_map: Dict[str, List[str]]) -> Dict[str, float]:
    """Map field-level scores to encoded feature columns."""
    mapped = {}
    for raw_col, weight in raw_weights.items():
        for sub_col in onehot_map.get(raw_col, [raw_col]):
            mapped[sub_col] = weight
    return mapped
