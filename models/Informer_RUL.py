import torch
import torch.nn as nn

from layers.attn import ProbAttention


class GCNLayer(nn.Module):
    """基础图卷积层：在传感器维度上进行邻接传播。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.projection = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adj):
        # x: [B, T, N]，adj: [N, N]
        x_t = x.transpose(1, 2)        # [B, N, T]
        fused = torch.matmul(adj, x_t) # [B, N, T]
        fused = fused.transpose(1, 2)  # [B, T, N]
        return self.norm(self.projection(fused))


class AST_InformerRUL(nn.Module):
    """
    AST-Informer (Advanced):
    1) 可学习邻接矩阵（A = sigmoid(A0 + ΔA)）
    2) 不确定性回归头（均值 + 对数方差）
    3) 支持导出 attention 权重用于可解释性
    """

    def __init__(
        self,
        adj,
        input_dim=14,
        d_model=96,
        n_heads=8,
        seq_len=30,
        dropout=0.1,
        learnable_graph=True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        # 固定先验图 A0（来源于相关性）
        self.register_buffer("adj_prior", adj)
        self.learnable_graph = learnable_graph
        if self.learnable_graph:
            # ΔA：可学习的图残差，初始为 0
            self.adj_delta = nn.Parameter(torch.zeros_like(adj))

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.seq_len = seq_len

        # 空间建模
        self.gcn = GCNLayer(input_dim, input_dim)

        # 时序建模
        self.input_proj = nn.Linear(input_dim, d_model)
        self.attn = ProbAttention(mask_flag=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

        # 主干特征回归头
        self.backbone_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * seq_len, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 均值预测头（RUL point estimate）
        self.mean_head = nn.Linear(128, 1)
        # 对数方差预测头（aleatoric uncertainty）
        self.logvar_head = nn.Linear(128, 1)

    def get_adjacency(self):
        """融合先验图与可学习图，并做对称化+归一化。"""
        if not self.learnable_graph:
            return self.adj_prior

        # A = sigmoid(A0 + ΔA)，限制在 [0,1]
        raw_adj = torch.sigmoid(self.adj_prior + self.adj_delta)
        # 强制对称，符合无向物理耦合关系
        raw_adj = 0.5 * (raw_adj + raw_adj.t())
        # 增强自环稳定性
        eye = torch.eye(raw_adj.size(0), device=raw_adj.device, dtype=raw_adj.dtype)
        raw_adj = raw_adj + eye

        # D^-1/2 A D^-1/2
        degree = raw_adj.sum(dim=1)
        d_inv_sqrt = torch.pow(torch.clamp(degree, min=1e-6), -0.5)
        d_mat = torch.diag(d_inv_sqrt)
        adj_norm = d_mat @ raw_adj @ d_mat
        return adj_norm

    def forward(self, x, return_weights=False, return_uncertainty=False):
        # 1) 图空间融合
        residual = x
        adj = self.get_adjacency()
        x = self.gcn(x, adj) + residual

        # 2) Informer 风格时序注意力
        x = self.input_proj(x)  # [B, T, d_model]
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.n_heads, self.head_dim)

        x, weights = self.attn(x, x, x, return_weights=return_weights)
        x = x.reshape(bsz, seq_len, -1)
        x = self.norm(x)

        # 3) 双头输出：均值 + 不确定性
        feat = self.backbone_head(x)
        mean = self.mean_head(feat)
        logvar = self.logvar_head(feat)
        logvar = torch.clamp(logvar, min=-6.0, max=4.0)  # 防止数值发散

        if return_weights and return_uncertainty:
            return mean, logvar, weights
        if return_uncertainty:
            return mean, logvar
        if return_weights:
            return mean, weights
        return mean
