import os
import random
from dataclasses import dataclass
import inspect

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from models.Informer_RUL import AST_InformerRUL


# ==========================================
# 1. 全局配置
# ==========================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_RUL = 125

FEATURES = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12",
    "s13", "s14", "s15", "s17", "s20", "s21",
]


@dataclass
class TrainConfig:
    train_file: str = "archive/train_FD001.txt"
    test_file: str = "archive/test_FD001.txt"
    test_label_file: str = "archive/RUL_FD001.txt"

    seq_len: int = 30
    input_dim: int = 14
    d_model: int = 96
    n_heads: int = 8

    epochs: int = 120
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0

    # 以发动机 ID 划分验证集，避免样本级泄露
    val_engine_ratio: float = 0.2

    # loss 权重
    lambda_asym: float = 1.0
    lambda_nll: float = 0.25
    lambda_rank: float = 0.05
    lambda_mono: float = 0.02
    lambda_score: float = 0.02
    lambda_graph_sparse: float = 1e-3

    # 可学习图
    graph_threshold: float = 0.6
    learnable_graph: bool = True
    graph_sparsity_target: float = 0.30

    # 训练策略
    patience: int = 20
    min_lr: float = 1e-5

    # 风险感知推理阈值：pred_adjusted = mean - k * sigma
    # k 越大越保守（更少晚报，但可能更早报）
    risk_k: float = 0.5

    # 自动超参搜索（模板）
    enable_hparam_search: bool = False


class CMAPSSSequenceDataset(Dataset):
    """保存序列样本，同时保留 engine_id 方便做 engine-level split。"""

    def __init__(self, x, y, engine_ids):
        self.x = x
        self.y = y
        self.engine_ids = engine_ids

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.engine_ids[idx]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_dataframe(file_path):
    col_names = ["id", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(file_path, sep=r"\s+", header=None, names=col_names)

    max_cycle = df.groupby("id")["cycle"].max().reset_index(name="max")
    df = df.merge(max_cycle, on="id", how="left")
    df["RUL"] = (df["max"] - df["cycle"]).clip(upper=MAX_RUL)
    df.drop(columns=["max"], inplace=True)
    return df


def build_engine_level_split(df, val_ratio=0.2, seed=42):
    """按发动机ID划分 train/val，严格避免同一台发动机样本跨集合。"""
    engine_ids = np.array(sorted(df["id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)

    n_val = max(1, int(len(engine_ids) * val_ratio))
    val_ids = set(engine_ids[:n_val].tolist())
    train_ids = set(engine_ids[n_val:].tolist())

    train_df = df[df["id"].isin(train_ids)].copy()
    val_df = df[df["id"].isin(val_ids)].copy()
    return train_df, val_df, train_ids, val_ids


def fit_and_transform_scaler(train_df, val_df, features):
    scaler = MinMaxScaler()
    train_df[features] = scaler.fit_transform(train_df[features])
    val_df[features] = scaler.transform(val_df[features])
    return train_df, val_df, scaler


def build_sequences_from_df(df, seq_len, features):
    seq_list, label_list, engine_list = [], [], []

    for eid in sorted(df["id"].unique()):
        unit_df = df[df["id"] == eid]
        feat = unit_df[features].values
        rul = unit_df["RUL"].values

        for i in range(len(unit_df) - seq_len):
            seq_list.append(feat[i : i + seq_len])
            label_list.append(rul[i + seq_len])
            engine_list.append(eid)

    x = torch.tensor(np.asarray(seq_list), dtype=torch.float32)
    y = torch.tensor(np.asarray(label_list), dtype=torch.float32).view(-1, 1)
    eids = torch.tensor(np.asarray(engine_list), dtype=torch.long)
    return CMAPSSSequenceDataset(x, y, eids)


def get_correlation_adj_matrix(df, features, threshold=0.6):
    corr = df[features].corr().abs().values
    adj = (corr > threshold).astype(np.float32)
    np.fill_diagonal(adj, 1.0)

    deg = np.sum(adj, axis=1)
    inv_sqrt_deg = np.power(np.clip(deg, a_min=1e-6, a_max=None), -0.5)
    d = np.diag(inv_sqrt_deg)
    adj_norm = d @ adj @ d
    return torch.tensor(adj_norm, dtype=torch.float32)


def asymmetric_mse_loss(mean_pred, target):
    """晚报惩罚增强：true RUL 越小，对高估误差惩罚越大。"""
    error = mean_pred - target
    dyn = torch.clamp(200.0 / (target + 1e-3), min=1.0, max=20.0)
    asym = torch.where(error > 0, error.pow(2) * dyn, error.pow(2))
    early_region_weight = torch.where(target > 100, torch.full_like(target, 0.2), torch.ones_like(target))
    return (asym * early_region_weight).mean()


def heteroscedastic_gaussian_nll(mean_pred, logvar_pred, target):
    """异方差高斯负对数似然：让模型学会“不确定就给更大方差”。"""
    precision = torch.exp(-logvar_pred)
    nll = 0.5 * (precision * (target - mean_pred).pow(2) + logvar_pred)
    return nll.mean()


def pairwise_ranking_loss(mean_pred, target, margin=0.0):
    """
    Pairwise ranking:
    若 target_i > target_j（i 更健康，RUL更高），应满足 pred_i >= pred_j。
    """
    p = mean_pred.view(-1)
    t = target.view(-1)

    diff_t = t.unsqueeze(1) - t.unsqueeze(0)
    diff_p = p.unsqueeze(1) - p.unsqueeze(0)

    mask = diff_t > 0
    if not torch.any(mask):
        return torch.tensor(0.0, device=mean_pred.device)

    violations = torch.relu(margin - diff_p[mask])
    return violations.mean()


def differentiable_cmapss_score_loss(mean_pred, target):
    """对官方Score做可导近似，训练阶段直接优化风险导向目标。"""
    d = (mean_pred - target).view(-1)
    neg = torch.exp(-d / 13.0) - 1.0
    pos = torch.exp(d / 10.0) - 1.0
    score = torch.where(d < 0, neg, pos)
    return score.mean()


def monotonic_regularization(mean_pred, target):
    """按真实RUL排序后，预测应尽量单调下降。"""
    p = mean_pred.view(-1)
    t = target.view(-1)
    idx = torch.argsort(t, descending=True)
    p_sorted = p[idx]
    return torch.relu(p_sorted[1:] - p_sorted[:-1]).mean()


def graph_sparsity_regularization(model, cfg: TrainConfig):
    """
    稀疏图正则：
    1) L1 促进稀疏；
    2) 约束平均连接强度接近目标稀疏度（可解释、可控）。
    """
    if not hasattr(model, "get_adjacency"):
        return torch.tensor(0.0, device=DEVICE)
    adj = model.get_adjacency()
    l1 = torch.mean(torch.abs(adj))
    density = torch.mean(adj)
    density_penalty = (density - cfg.graph_sparsity_target) ** 2
    return l1 + density_penalty


def composite_loss(mean_pred, logvar_pred, target, cfg: TrainConfig, model=None):
    l_asym = asymmetric_mse_loss(mean_pred, target)
    l_nll = heteroscedastic_gaussian_nll(mean_pred, logvar_pred, target)
    l_rank = pairwise_ranking_loss(mean_pred, target)
    l_mono = monotonic_regularization(mean_pred, target)
    l_score = differentiable_cmapss_score_loss(mean_pred, target)
    l_sparse = graph_sparsity_regularization(model, cfg) if model is not None else torch.tensor(0.0, device=mean_pred.device)

    total = (
        cfg.lambda_asym * l_asym
        + cfg.lambda_nll * l_nll
        + cfg.lambda_rank * l_rank
        + cfg.lambda_mono * l_mono
        + cfg.lambda_score * l_score
        + cfg.lambda_graph_sparse * l_sparse
    )

    parts = {
        "asym": l_asym.detach(),
        "nll": l_nll.detach(),
        "rank": l_rank.detach(),
        "mono": l_mono.detach(),
        "score": l_score.detach(),
        "sparse": l_sparse.detach(),
    }
    return total, parts


def evaluate_fd001(model, test_file, label_file, scaler, seq_len, features, risk_k=0.0):
    model.eval()
    col_names = ["id", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
    df_test = pd.read_csv(test_file, sep=r"\s+", header=None, names=col_names)
    true_rul = pd.read_csv(label_file, sep=r"\s+", header=None).values.flatten().clip(max=MAX_RUL)

    df_test[features] = scaler.transform(df_test[features])

    last_sequences = []
    for engine_id in sorted(df_test["id"].unique()):
        engine_data = df_test[df_test["id"] == engine_id]
        if len(engine_data) >= seq_len:
            seq = engine_data[features].values[-seq_len:]
        else:
            pad = np.zeros((seq_len - len(engine_data), len(features)))
            seq = np.vstack((pad, engine_data[features].values))
        last_sequences.append(seq)

    x_test = torch.tensor(np.asarray(last_sequences), dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        mean_pred, logvar_pred = model(x_test, return_uncertainty=True)
        pred = mean_pred.squeeze(-1).cpu().numpy()
        sigma = np.sqrt(np.exp(logvar_pred.squeeze(-1).cpu().numpy()))

    # 风险感知推理：保守策略，降低晚报风险
    pred = pred - risk_k * sigma
    pred = np.clip(pred, a_min=0.0, a_max=None)
    errors = pred - true_rul

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    score = float(np.sum(np.where(errors < 0, np.exp(-errors / 13) - 1, np.exp(errors / 10) - 1)))
    late = int(np.sum(errors > 0))

    print("\n🌟 FD001 测试集最终评估 🌟")
    print(f"RMSE: {rmse:.4f}")
    print(f"Score: {score:.2f}")
    print(f"晚报台数: {late}/{len(true_rul)}")
    print(f"平均预测不确定性(std): {float(np.mean(sigma)):.4f}")
    print(f"风险阈值系数 k: {risk_k:.2f}")
    return {
        "rmse": rmse,
        "score": score,
        "late": late,
        "uncertainty_std": float(np.mean(sigma)),
        "risk_k": risk_k,
    }


def build_model_new_signature(cfg: TrainConfig, adj_init):
    """
    仅接受新签名（不再做旧版兼容）：
    AST_InformerRUL.__init__(..., learnable_graph=...)
    AST_InformerRUL.forward(..., return_uncertainty=True)
    """
    init_sig = inspect.signature(AST_InformerRUL.__init__)
    fwd_sig = inspect.signature(AST_InformerRUL.forward)

    required_init = ["learnable_graph"]
    required_fwd = ["return_uncertainty"]

    missing_init = [k for k in required_init if k not in init_sig.parameters]
    missing_fwd = [k for k in required_fwd if k not in fwd_sig.parameters]

    if missing_init or missing_fwd:
        raise TypeError(
            "检测到你本地 models/Informer_RUL.py 不是新签名版本。"
            f"缺失 init 参数: {missing_init}, 缺失 forward 参数: {missing_fwd}。"
            "请升级/替换本地模型文件后再训练。"
        )

    model = AST_InformerRUL(
        adj=adj_init,
        input_dim=cfg.input_dim,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        seq_len=cfg.seq_len,
        learnable_graph=cfg.learnable_graph,
    )
    return model.to(DEVICE)


def train(cfg: TrainConfig, seed=SEED):
    set_seed(seed)

    # 1) 加载并构建标签
    full_df = load_train_dataframe(cfg.train_file)

    # 2) engine-level split
    train_df, val_df, train_ids, val_ids = build_engine_level_split(
        full_df, val_ratio=cfg.val_engine_ratio, seed=SEED
    )
    print(f"训练发动机数量: {len(train_ids)} | 验证发动机数量: {len(val_ids)} | Seed={seed}")

    # 3) 统一Scaler：仅用训练发动机拟合
    train_df, val_df, scaler = fit_and_transform_scaler(train_df, val_df, FEATURES)

    # 4) 序列构建
    train_dataset = build_sequences_from_df(train_df, cfg.seq_len, FEATURES)
    val_dataset = build_sequences_from_df(val_df, cfg.seq_len, FEATURES)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    # 5) 初始化邻接矩阵（先验图来自训练引擎数据）
    adj_init = get_correlation_adj_matrix(train_df, FEATURES, threshold=cfg.graph_threshold).to(DEVICE)

    # 6) 模型
    model = build_model_new_signature(cfg, adj_init)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_val = float("inf")
    bad_epochs = 0

    print("\n🚀 开始训练 AST-Informer++ (可学习图 + 不确定性 + 排序约束 + Score近似) ...")

    for epoch in range(1, cfg.epochs + 1):
        # -------- train --------
        model.train()
        train_total = 0.0

        for bx, by, _ in train_loader:
            bx = bx.to(DEVICE)
            by = by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
                mean_pred, logvar_pred = model(bx, return_uncertainty=True)
                loss, _ = composite_loss(mean_pred, logvar_pred, by, cfg, model=model)

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            train_total += loss.item()

        train_total /= max(1, len(train_loader))

        # -------- val --------
        model.eval()
        val_total = 0.0
        val_parts_sum = {"asym": 0.0, "nll": 0.0, "rank": 0.0, "mono": 0.0, "score": 0.0, "sparse": 0.0}

        with torch.no_grad():
            for bx, by, _ in val_loader:
                bx = bx.to(DEVICE)
                by = by.to(DEVICE)
                mean_pred, logvar_pred = model(bx, return_uncertainty=True)
                loss, parts = composite_loss(mean_pred, logvar_pred, by, cfg, model=model)
                val_total += loss.item()
                for k in val_parts_sum:
                    val_parts_sum[k] += float(parts[k].item())

        val_total /= max(1, len(val_loader))
        for k in val_parts_sum:
            val_parts_sum[k] /= max(1, len(val_loader))

        scheduler.step()

        if epoch == 1 or epoch % 10 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch:03d}/{cfg.epochs}] "
                f"Train={train_total:.4f} | Val={val_total:.4f} | LR={lr_now:.6f} | "
                f"ValParts(asym={val_parts_sum['asym']:.3f}, nll={val_parts_sum['nll']:.3f}, "
                f"rank={val_parts_sum['rank']:.3f}, mono={val_parts_sum['mono']:.3f}, "
                f"score={val_parts_sum['score']:.3f}, sparse={val_parts_sum['sparse']:.3f})"
            )

        if val_total < best_val:
            best_val = val_total
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                },
                "ast_informer_plus_best.pth",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"⏹️ 触发早停：epoch={epoch}, best_val={best_val:.4f}")
                break

    # 7) 最优模型评估
    ckpt = torch.load("ast_informer_plus_best.pth", map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    metrics = {
        "best_val_loss": float(best_val),
        "seed": seed,
        "train_engines": len(train_ids),
        "val_engines": len(val_ids),
    }
    if os.path.exists(cfg.test_file) and os.path.exists(cfg.test_label_file):
        eval_metrics = evaluate_fd001(
            model=model,
            test_file=cfg.test_file,
            label_file=cfg.test_label_file,
            scaler=scaler,
            seq_len=cfg.seq_len,
            features=FEATURES,
            risk_k=cfg.risk_k,
        )
        metrics.update(eval_metrics)
    return metrics


def run_hyperparameter_search():
    """
    轻量超参搜索模板（可扩展为 Optuna/Ray Tune）：
    当前模板优先搜索更影响 Score 与晚报率的风险参数和损失权重。
    """
    search_space = [
        {"risk_k": 0.3, "lambda_rank": 0.03, "lambda_score": 0.02},
        {"risk_k": 0.5, "lambda_rank": 0.05, "lambda_score": 0.03},
        {"risk_k": 0.7, "lambda_rank": 0.08, "lambda_score": 0.05},
    ]
    best = {"score": float("inf"), "cfg": None}
    for idx, params in enumerate(search_space, start=1):
        cfg = TrainConfig()
        cfg.risk_k = params["risk_k"]
        cfg.lambda_rank = params["lambda_rank"]
        cfg.lambda_score = params["lambda_score"]
        print(f"\n===== 搜索试验 {idx}/{len(search_space)}: {params} =====")
        train(cfg)
        # 实际科研建议：在 train() 返回指标后在此比较并记录
        # 这里保留模板，不强耦合训练返回结构，便于你后续接入 WandB/MLflow
        best["cfg"] = cfg
    return best


if __name__ == "__main__":
    config = TrainConfig()
    if config.enable_hparam_search:
        run_hyperparameter_search()
    else:
        train(config)
