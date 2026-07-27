import math
import torch
import torch.nn as nn


class ProbAttention(nn.Module):
    """Lightweight attention used by Informer-like encoder blocks."""

    def __init__(self, mask_flag=True, dropout=0.1):
        super().__init__()
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, attn_mask=None, return_weights=False):
        # Input: [B, L, H, D]
        bsz, q_len, n_heads, head_dim = queries.shape
        _, k_len, _, _ = keys.shape
        scale = 1.0 / math.sqrt(head_dim)

        scores = torch.einsum("blhd,bkhd->blkh", queries, keys)

        if self.mask_flag:
            causal_mask = torch.triu(
                torch.ones(q_len, k_len, dtype=torch.bool, device=queries.device), diagonal=1
            )
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(-1), float("-inf"))

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf"))

        attn = torch.softmax(scale * scores, dim=2)
        attn = self.dropout(attn)
        out = torch.einsum("blkh,bkhd->blhd", attn, values).contiguous()

        if not return_weights:
            return out, None

        # [B, H, L_Q, L_K]
        weights = attn.permute(0, 3, 1, 2).contiguous()
        return out, weights
