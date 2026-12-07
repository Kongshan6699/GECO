"""End-to-end GECO pipeline: encode, weight, discover cohorts, and explain.

The command-line entry point reads a CSV, asks for a goal and dataset
description, runs Modules 1-4, and writes the encoded matrix, field weights,
cluster labels and console log to an output directory."""

import argparse
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from geco.preprocessor import UnifiedPreprocessor
from geco.weights import (
    GoalWeightGenerator,
    conversation_history_from_results,
    weights_package_to_file_format,
)
from geco.cluster import GoalGuidedTNNEngine


CSV_PATH = "voting.csv"


WEIGHT_ROUNDS = 10
LABEL_COLUMN = "聚类标签"
FEATURE_TYPES = {"numeric": "数值", "categorical": "类别", "text": "文本"}
LABEL_NAMES = {
    "class", "class1", "class2", "class3", "label", "target", "churn", "id", "index", "customerid",
    "diseasetype", "outcome", "seriousdlqin2yrs", "unnamed0", "cluster",
    "clusterid", "clusterlabel", "truelabel", "标签", "真实标签", "聚类标签", "簇序号",
}
TYPE_ALIASES = {
    "数值": "numeric", "numeric": "numeric", "num": "numeric",
    "类别": "categorical", "categorical": "categorical", "cat": "categorical",
    "文本": "text", "text": "text", "txt": "text",
}


def print_section(title):
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def is_label_column(name):
    normalized = "".join(char for char in name.casefold() if char.isalnum())
    return normalized in LABEL_NAMES or (
        normalized.startswith(LABEL_COLUMN) and normalized[len(LABEL_COLUMN):].isdigit()
    )


def _detect_type(df, col):
    """Infer the type of one column with the preprocessor rules."""

    return UnifiedPreprocessor()._infer_column_types(df[[col]])[col]


def infer_column_types(df):
    return {col: _detect_type(df, col) for col in df.columns}


def confirm_features(df, requested_features=None):

    all_features = [col for col in df.columns if not is_label_column(col)]
    excluded = [col for col in df.columns if is_label_column(col)]
    if excluded:
        print("已排除标签列和标识列：" + "、".join(excluded))
    if not all_features:
        raise ValueError("排除标签列和标识列后，没有可选特征")
    feature_types = {}

    print(f"\n检测到 {len(all_features)} 个特征（自动推测类型）：")
    for i, col in enumerate(all_features, 1):
        ftype = _detect_type(df, col)
        feature_types[col] = ftype
        type_label = {'numeric': '数值', 'categorical': '类别', 'text': '文本'}[ftype]
        print(f" [{i}] {col} ({type_label})")

    print()
    print("是否有类型推测错误的？输入 '序号 类型' 纠正（如：7 文本）")
    print("多个用逗号分隔（如：7 文本,4 数值），没有则直接回车")
    while True:
        correction = input("> ").strip()
        if not correction:
            break
        try:
            updates = {}
            for item in correction.replace("，", ",").split(","):
                number, alias = item.replace("=", " ").split()
                index = int(number)
                kind = TYPE_ALIASES.get(alias.casefold())
                if not 1 <= index <= len(all_features) or kind is None:
                    raise ValueError
                updates[all_features[index - 1]] = kind
        except ValueError:
            print("请输入有效的序号和类型（数值、类别或文本）。")
            continue
        feature_types.update(updates)
        for col, kind in updates.items():
            print(f"  已修正：{col} → {FEATURE_TYPES[kind]}")

    print()


    if requested_features is None:
        print("请输入要使用的特征编号（逗号分隔，如：1,2,3）")
        print("直接回车使用全部候选特征")
        while True:
            selection = input("> ").strip()
            if not selection or selection.casefold() == "all":
                selected_cols = all_features
                break
            try:
                indices = [int(x) for x in selection.replace("，", ",").split(",")]
                if len(set(indices)) != len(indices) or any(
                    not 1 <= num <= len(all_features) for num in indices
                ):
                    raise ValueError
            except ValueError:
                print("请重新输入有效且不重复的特征编号。")
                continue
            selected_cols = [all_features[num - 1] for num in indices]
    else:
        selected_cols = requested_features
        if len(set(selected_cols)) != len(selected_cols) or any(
            col not in feature_types for col in selected_cols
        ):
            raise ValueError("--features 必须是未被排除且不重复的特征列名")

    print(f"\n使用特征：{'、'.join(selected_cols)}")
    print()
    return selected_cols, {col: feature_types[col] for col in selected_cols}


def prompt_required(message):
    while True:
        value = input(message).strip()
        if value:
            return value
        print("请输入内容。")


class GoalClusteringPipeline:
    """Run the four GECO modules end to end."""

    def __init__(self,
                 api_key: Optional[str] = None,
                 model_module2: str = "deepseek-flash",
                 model_module4: str = "deepseek-flash",
                 engine_params: Optional[Dict] = None,
                 out_dir: Optional[str] = None):
        """Store API, model and output settings."""
        if engine_params:
            raise ValueError(
                "模块三使用引擎内部配置，engine_params 必须为空。"
            )
        self.api_key = api_key
        self.model_module2 = model_module2
        self.model_module4 = model_module4
        self.out_dir = out_dir

        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)


    def run(self,
            data: Union[str, pd.DataFrame],
            goal: str,
            dataset_description: Optional[str] = None,
            feature_names: Optional[List[str]] = None,
            goal_id: str = "G1",
            weights_cache: Optional[str] = None,
            column_types: Optional[Dict[str, str]] = None,
            explain: bool = True,
            verbose: bool = True) -> Dict:
        """Run encoding, weighting, clustering and optional explanation."""

        source = isinstance(data, (str, os.PathLike))
        df = pd.read_csv(data) if source else data.copy()
        if feature_names is None:
            feature_names = [c for c in df.columns if not is_label_column(c)]
        if not feature_names:
            raise ValueError("至少选择一个特征")
        if self.out_dir and source:
            original = pd.read_csv(data, dtype=str, keep_default_na=False)
        else:
            original = df.copy()
        if verbose:
            print_section("模块一：异构编码和标准化")
        if column_types is None:
            column_types = infer_column_types(df[feature_names])
        column_types = {name: column_types[name] for name in feature_names}
        pre = UnifiedPreprocessor(api_key=self.api_key)
        artifacts = {}
        output = Path(self.out_dir) if self.out_dir else None
        X = pre.fit_transform(df[feature_names], column_types=column_types,
                              target_concept=goal,
                              dataset_description=dataset_description)
        enc_feats = list(pre.feature_names_)

        src_of = {enc: orig for orig, subs in (pre.onehot_map_ or {}).items()
                  for enc in subs}

        if output:
            for key, filename, matrix in (
                ("encoded", "encoded", pre.X_encoded_),
                ("standardized", "standardized", X),
            ):
                path = output / f"{filename}.csv"
                pd.DataFrame(matrix, columns=enc_feats).to_csv(path, index=False, encoding="utf-8-sig")
                artifacts[key] = str(path)

        if verbose:
            print_section(f"模块二：特征评分")
        if weights_cache:
            with open(weights_cache, encoding="utf-8") as handle:
                cached = json.load(handle)
            if cached.get("goals", {}).get(goal_id) != goal:
                raise ValueError("权重缓存中的目标与本次目标不一致")
            weight_records = cached["weights"][goal_id]
            results_m1 = {}
            for name in feature_names:
                record = weight_records.get(name, {})
                if len(record.get("round_scores", [])) != WEIGHT_ROUNDS or len(
                    record.get("round_reasons", [])
                ) != WEIGHT_ROUNDS:
                    raise ValueError(f"权重缓存中的 {name} 缺少完整的 {WEIGHT_ROUNDS} 轮分数和理由")
                results_m1[name] = {**record, "raw_score": record["raw"]}
            strengths = np.array([results_m1[name]["strength"] for name in feature_names])
            signs = np.array([results_m1[name]["sign"] for name in feature_names])
        else:
            if not self.api_key:
                raise ValueError("运行模块二需要 DEEPSEEK_API_KEY")
            generator = GoalWeightGenerator(
                api_key=self.api_key, model=self.model_module2, n_rounds=WEIGHT_ROUNDS
            )
            package = generator.generate_goal_weights(
                feature_names, goal, dataset_description, verbose=False
            )
            strengths, signs = package["weights"], package["signs"]
            results_m1 = package["results"]

        score_matrix = np.array(
            [results_m1[name]["round_scores"] for name in feature_names], dtype=float
        ).T
        if score_matrix.shape != (WEIGHT_ROUNDS, len(feature_names)) or not np.isfinite(score_matrix).all():
            raise ValueError("模块二必须为每个参与分析的特征提供十个有限评分")
        median_rows = [
            {
                "特征": name,
                "中位数评分": record["raw_score"],
                "解释": record["reasoning"],
                "解释来源轮次": record["representative_round"],
            }
            for name, record in results_m1.items()
        ]
        if output:
            weights_path = output / "weights.json"
            weights = weights_package_to_file_format(goal_id, goal, feature_names, results_m1)
            weights_path.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")
            median_path = output / "weight_medians.csv"
            pd.DataFrame(median_rows).to_csv(median_path, index=False, encoding="utf-8-sig")
            artifacts.update(weights=str(weights_path), weight_medians=str(median_path))
        if verbose:
            print_section("特征中位数评分")
            for row in median_rows:
                print(f"\n  {row['特征']}：{row['中位数评分']:+.2f} 分")
                print(f"    解释：{row['解释']}")

        conv_history = conversation_history_from_results(feature_names, results_m1)


        if verbose:
            print_section("模块三：聚类")
        engine = GoalGuidedTNNEngine()
        idx = {f: i for i, f in enumerate(feature_names)}
        s_enc = score_matrix[:, [idx[src_of[f]] for f in enc_feats]]
        g_enc = np.array([signs[idx[src_of[f]]] for f in enc_feats], dtype=int)
        encoded_types = [str(column_types[src_of[f]]).lower() for f in enc_feats]
        cat_mask = np.array([kind in {"categorical", "text"} for kind in encoded_types], dtype=bool)
        res = engine.fit(X, s_enc, cat_mask, signs=g_enc, feature_types=encoded_types)
        if verbose:
            print(f"  选定的 k：{res.selected_k}")


        explanation = None
        display_labels = res.labels + 1
        if explain:
            if verbose:
                print_section("模块四：簇命名、解释与目标簇判定")
            if not self.api_key:
                raise ValueError("explain=True 需要 api_key")
            from geco.explainer import ResultExplainer
            explainer = ResultExplainer(api_key=self.api_key, model=self.model_module4)
            explanation = explainer.analyze(
                X, display_labels, goal,
                feature_names=enc_feats,
                preprocessor=pre,
                conversation_history=conv_history,
                dataset_description=dataset_description,
            )

        if explanation is not None:
            names = {int(cid): name for cid, name in explanation["cluster_names"].items()}
            targets = {int(cid) for cid in explanation["target_clusters"]}
            if set(names) != set(display_labels.tolist()) or not targets.issubset(names):
                raise ValueError("模块四返回的簇序号与聚类结果不一致")
            if verbose:
                print_cluster_report(explanation, names, targets, display_labels)
            if output:
                if len(original) != len(res.labels):
                    raise ValueError("聚类标签与原始数据行数不一致")
                label_column = LABEL_COLUMN
                suffix = 2
                while label_column in original.columns:
                    label_column = f"{LABEL_COLUMN}_{suffix}"
                    suffix += 1
                original[label_column] = [
                    f"簇 {cid}｜{names[int(cid)]}" + ("（目标簇）" if cid in targets else "")
                    for cid in display_labels
                ]
                result_path = output / "clustered_original.csv"
                original.to_csv(result_path, index=False, encoding="utf-8-sig")
                artifacts["clustered_original"] = str(result_path)
        if verbose and output:
            print_section("运行完成")

        return {"labels": res.labels, "engine_result": res,
                "weights": {"strengths": strengths, "signs": signs,
                            "results": results_m1},
                "conversation_history": conv_history,
                "explanation": explanation, "artifacts": artifacts}


def print_cluster_report(explanation, names, targets, labels):
    scores = {int(cid): record for cid, record in explanation["cluster_scores"].items()}
    print_section("各簇解释")
    for cid, name in sorted(names.items()):
        record = scores.get(cid, {})
        status = "（目标簇）" if cid in targets else ""
        print(f"\n  簇序号：{cid}{status}")
        print(f"  簇名称：{name}")
        print(f"  样本数：{np.count_nonzero(labels == cid)}")
        if "score" in record:
            print(f"  分数：{record['score']:.2f}")
        if record.get("reasoning"):
            print(f"  解释：{record['reasoning']}")
        if record.get("target_basis"):
            print(f"  目标判定依据：{record['target_basis']}")

    print_section("总体决策")
    print("  目标簇：" + ("、".join(map(str, sorted(targets))) or "无"))
    print(f"  目标群体人数：{np.count_nonzero(np.isin(labels, list(targets)))}")
    raw_decision = explanation.get("explanation")
    if not raw_decision:
        return
    decision = json.loads(raw_decision)
    if not isinstance(decision, dict):
        print(f"  决策：{decision}")
        return
    for key, title in (
        ("decision", "决策"),
        ("rationale", "总体依据"),
        ("actions", "行动建议"),
        ("risks", "风险提示"),
    ):
        value = decision.get(key)
        if not value:
            continue
        if isinstance(value, list):
            print(f"  {title}：")
            for item in value:
                print(f"    - {item}")
        else:
            print(f"  {title}：{value}")


class TerminalLog:
    """Write console output to both the terminal and a log file."""

    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
        return len(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    ap = argparse.ArgumentParser(description="目标引导图编辑聚类端到端流水线")
    ap.add_argument("--csv", help="临时指定数据 CSV，覆盖文件开头的 CSV_PATH")
    ap.add_argument("--goal", help="用户分群目标，省略则终端输入")
    ap.add_argument("--goal-id", default="G1")
    ap.add_argument("--dataset-description", default=None)
    ap.add_argument("--features", default=None, help="逗号分隔的特征列，省略则在终端选择")
    ap.add_argument("--weights-cache", default=None, help="权重缓存 json（跳过模块二）")
    ap.add_argument("--no-explain", action="store_true", help="跳过模块四")
    ap.add_argument("--out", help="指定输出目录，默认在输入 CSV 同目录下创建 文件名_result")
    args = ap.parse_args()

    try:
        csv_path = (
            Path(args.csv).expanduser()
            if args.csv is not None
            else Path(__file__).resolve().parent / Path(CSV_PATH).expanduser()
        )
        if not csv_path.is_file():
            raise ValueError(f"找不到数据集 {csv_path}。请检查文件开头的 CSV_PATH 或 --csv。")
        out_dir = Path(args.out) if args.out is not None else csv_path.with_name(f"{csv_path.stem}_result")
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "terminal_output.txt"
        with log_path.open("w", encoding="utf-8") as log:
            with redirect_stdout(TerminalLog(sys.stdout, log)), redirect_stderr(TerminalLog(sys.stderr, log)):
                try:
                    run_interactive(args, csv_path, out_dir)
                    print(f"  终端记录：{log_path.name}")
                except (ValueError, KeyError, OSError, EOFError, RuntimeError) as exc:
                    ap.exit(2, f"运行失败：{exc}\n")
    except (ValueError, KeyError, OSError, EOFError, RuntimeError) as exc:
        ap.exit(2, f"运行失败：{exc}\n")


def run_interactive(args, csv_path, out_dir):
    print()
    print("目标驱动型聚类框架")
    print()


    print(f"数据集：{csv_path.name}")
    df = pd.read_csv(csv_path)
    print(f"数据加载完成: {len(df)} 条记录")
    print()
    requested = [name.strip() for name in args.features.split(",")] if args.features else None
    features, types = confirm_features(df, requested)

    description = args.dataset_description or prompt_required("请输入数据集描述：")
    goal = args.goal or prompt_required("请输入分群目标：")
    print(f"\n数据集描述：{description}")
    print(f"分群目标：{goal}")

    pipeline = GoalClusteringPipeline(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        out_dir=out_dir,
    )
    pipeline.run(
        csv_path, goal=goal, dataset_description=description,
        feature_names=features, column_types=types, goal_id=args.goal_id,
        weights_cache=args.weights_cache, explain=not args.no_explain,
    )


if __name__ == "__main__":
    main()
