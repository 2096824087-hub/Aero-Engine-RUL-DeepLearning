"""
论文实验脚手架（AST-Informer++）
================================
功能：
1) 多随机种子实验（默认 5 seeds）
2) 消融实验（关掉特定组件）
3) 跨子集泛化（FD001~FD004）
4) 风险阈值 risk_k 扫描并输出 Pareto 曲线
5) 导出 CSV 与投稿图

说明：
- 复用 `001train_informer.py` 中的 TrainConfig/train 接口。
- 运行前请确保 archive/ 下包含对应 FD00X 数据文件。
"""

import os
import copy
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import importlib.util

# 由于文件名以数字开头，不能直接 `import 001train_informer`
spec = importlib.util.spec_from_file_location("train_informer_module", "001train_informer.py")
train_module = importlib.util.module_from_spec(spec)
if spec is None or spec.loader is None:
    raise ImportError("无法加载 001train_informer.py，请检查文件路径。")
spec.loader.exec_module(train_module)
TrainConfig = train_module.TrainConfig
train = train_module.train


OUTPUT_DIR = "paper_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def summarize_group(df, group_cols, metric_cols):
    """按组输出 mean/std，形成论文可直接引用表格。"""
    agg_dict = {m: ["mean", "std"] for m in metric_cols}
    summary = df.groupby(group_cols, as_index=False).agg(agg_dict)
    summary.columns = ["_".join(c).strip("_") for c in summary.columns.values]
    return summary


def run_multi_seed(cfg: TrainConfig, seeds=(42, 52, 62, 72, 82), tag="fd001_main"):
    print("\n================ 多随机种子实验 开始 ================\n")
    rows = []
    for sd in seeds:
        print(f"[Multi-Seed] 正在训练 Seed={sd} ...")
        m = train(copy.deepcopy(cfg), seed=sd)
        m["exp"] = tag
        m["subset"] = os.path.basename(cfg.train_file).replace("train_", "").replace(".txt", "")
        rows.append(m)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, f"multiseed_{tag}.csv")
    df.to_csv(csv_path, index=False)

    summary = summarize_group(df, ["exp", "subset"], ["rmse", "score", "late", "uncertainty_std"])
    summary_path = os.path.join(OUTPUT_DIR, f"multiseed_summary_{tag}.csv")
    summary.to_csv(summary_path, index=False)

    # 画图：多种子 RMSE/Score 分布
    fig_path = os.path.join(OUTPUT_DIR, f"multiseed_boxplot_{tag}.png")
    plt.figure(figsize=(8, 5))
    plt.boxplot([df["rmse"].values, df["score"].values], labels=["RMSE", "Score"])
    plt.title(f"Multi-seed Distribution ({tag})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"✅ 多种子结果已保存: {csv_path}")
    print(f"✅ 多种子汇总已保存: {summary_path}")
    print(f"✅ 多种子图已保存: {fig_path}")
    print("\n================ 多随机种子实验 结束 ================\n")
    return df, summary


def run_ablation(cfg: TrainConfig, seed=42):
    """消融设计：逐个去掉关键模块。"""
    print("\n================ 消融实验 开始 ================\n")
    settings = {
        "full": {},
        "no_rank": {"lambda_rank": 0.0},
        "no_mono": {"lambda_mono": 0.0},
        "no_score": {"lambda_score": 0.0},
        "no_sparse": {"lambda_graph_sparse": 0.0},
        "no_uncertainty": {"lambda_nll": 0.0},
        "fixed_graph": {"learnable_graph": False},
    }

    rows = []
    for name, patch in settings.items():
        print(f"[Ablation] 正在训练配置: {name}")
        c = copy.deepcopy(cfg)
        for k, v in patch.items():
            setattr(c, k, v)
        m = train(c, seed=seed)
        m["ablation"] = name
        rows.append(m)

    df = pd.DataFrame(rows)
    out = os.path.join(OUTPUT_DIR, "ablation_results.csv")
    df.to_csv(out, index=False)

    # 画图：消融 Score 柱状图
    fig_path = os.path.join(OUTPUT_DIR, "ablation_score_bar.png")
    plt.figure(figsize=(9, 5))
    plt.bar(df["ablation"], df["score"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Score (lower is better)")
    plt.title("Ablation Study on Score")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"✅ 消融结果已保存: {out}")
    print(f"✅ 消融图已保存: {fig_path}")
    print("\n================ 消融实验 结束 ================\n")
    return df


def run_cross_subset(seed=42):
    """跨子集泛化：FD001~FD004。"""
    print("\n================ 跨子集实验 开始 ================\n")
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    rows = []

    for fd in subsets:
        print(f"[Cross-Subset] 正在训练子集: {fd}")
        cfg = TrainConfig(
            train_file=f"archive/train_{fd}.txt",
            test_file=f"archive/test_{fd}.txt",
            test_label_file=f"archive/RUL_{fd}.txt",
        )
        m = train(cfg, seed=seed)
        m["subset"] = fd
        rows.append(m)

    df = pd.DataFrame(rows)
    out = os.path.join(OUTPUT_DIR, "cross_subset_results.csv")
    df.to_csv(out, index=False)

    # 画图：跨子集 RMSE/Score 对比
    fig_path = os.path.join(OUTPUT_DIR, "cross_subset_rmse_score.png")
    x = np.arange(len(df))
    width = 0.38
    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, df["rmse"], width=width, label="RMSE")
    plt.bar(x + width / 2, df["score"], width=width, label="Score")
    plt.xticks(x, df["subset"])
    plt.title("Cross-subset Generalization (FD001~FD004)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

    print(f"✅ 跨子集结果已保存: {out}")
    print(f"✅ 跨子集图已保存: {fig_path}")
    print("\n================ 跨子集实验 结束 ================\n")
    return df


def run_risk_k_sweep(cfg: TrainConfig, seed=42, risk_values=None):
    """阈值策略实验：risk_k 扫描 + Pareto 曲线。"""
    print("\n================ risk_k 扫描实验 开始 ================\n")
    if risk_values is None:
        risk_values = np.linspace(0.0, 1.2, 13)

    rows = []
    for rk in risk_values:
        print(f"[risk_k sweep] 正在训练 risk_k={float(rk):.2f}")
        c = copy.deepcopy(cfg)
        c.risk_k = float(rk)
        m = train(c, seed=seed)
        rows.append(m)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, "risk_k_sweep.csv")
    df.to_csv(out_csv, index=False)

    # Pareto: Score vs Late（点大小表示 RMSE）
    plt.figure(figsize=(8, 6))
    plt.scatter(df["score"], df["late"], s=np.clip(df["rmse"] * 8, 20, 300), alpha=0.8)
    for _, r in df.iterrows():
        plt.text(r["score"], r["late"], f"k={r['risk_k']:.2f}", fontsize=8)
    plt.xlabel("C-MAPSS Score (lower is better)")
    plt.ylabel("Late Predictions (lower is better)")
    plt.title("Pareto-like Tradeoff: Score vs Late (size~RMSE)")
    plt.grid(alpha=0.3)
    out_png = os.path.join(OUTPUT_DIR, "pareto_riskk_score_late.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"✅ risk_k 扫描结果: {out_csv}")
    print(f"✅ Pareto 图已保存: {out_png}")
    print("\n================ risk_k 扫描实验 结束 ================\n")
    return df


def run_all():
    """一键跑论文核心实验模板。"""
    base_cfg = TrainConfig()

    # 1) 多种子主实验（建议用于主结果）
    run_multi_seed(base_cfg)

    # 2) 消融
    run_ablation(base_cfg)

    # 3) 跨子集泛化
    run_cross_subset()

    # 4) 阈值扫描
    run_risk_k_sweep(base_cfg)
    print("\n🎉 全部实验已完成！请查看 paper_outputs/ 下的 CSV 和 PNG 文件。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AST-Informer++ 论文实验脚手架")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "multiseed", "ablation", "cross_subset", "risk_sweep"],
        help="选择运行模式，避免误以为单次训练后还在继续。",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子（对单模式生效）")
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.mode == "all":
        run_all()
    elif args.mode == "multiseed":
        run_multi_seed(cfg)
    elif args.mode == "ablation":
        run_ablation(cfg, seed=args.seed)
    elif args.mode == "cross_subset":
        run_cross_subset(seed=args.seed)
    elif args.mode == "risk_sweep":
        run_risk_k_sweep(cfg, seed=args.seed)
