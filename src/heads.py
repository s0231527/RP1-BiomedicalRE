"""Pair classification heads.

Every head receives the same inputs and returns ONE logit per concept pair:

    emb1, emb2 : [hidden]          concept embeddings
    context    : [hidden]          mean [CLS] embedding of the relevant window(s)
    memory     : [tokens, hidden]  document tokens (only built when `requires_memory`)

To add a new head (e.g. a GCN): subclass `PairHead`, implement `forward`, and
register it in `HEAD_REGISTRY` and in `config.HEADS`.
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn

from config import ExperimentConfig


def make_mlp(in_dim: int, hidden_dims: Sequence[int], dropout: float = 0.0) -> nn.Sequential:
    """Linear -> GELU -> Dropout blocks followed by a final Linear(.., 1)."""
    layers, previous = [], in_dim
    for dim in hidden_dims:
        layers += [nn.Linear(previous, dim), nn.GELU(), nn.Dropout(dropout)]
        previous = dim
    layers.append(nn.Linear(previous, 1))
    return nn.Sequential(*layers)


class PairHead(nn.Module):
    """Interface of all pair classification heads."""
    requires_memory = False  # True -> the model builds the token-level memory for this head

    def forward(self, emb1, emb2, context, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError


class SelfFeaturedHead(PairHead):
    """Hand-crafted symmetric pair features fed to an MLP.

    x = [e1 + e2 ; |e1 - e2| ; e1 * e2 ; context]   -> 4 * hidden
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = make_mlp(4 * hidden_size, (512, 64))

    def forward(self, emb1, emb2, context, memory=None):
        features = torch.cat([emb1 + emb2, torch.abs(emb1 - emb2), emb1 * emb2, context], dim=0)
        return self.mlp(features).squeeze(-1)


class AttentionHead(PairHead):
    """Transformer decoder: the two concepts are the queries, the document tokens
    are keys/values. The decoded concepts are mean-pooled (order-invariant) and
    classified by an MLP. No manual pair features are used."""

    requires_memory = True

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        feedforward: int,
        num_layers: int,
        dropout: float,
        classifier_dropout: float,
    ):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.mlp = make_mlp(hidden_size, (512, 64), classifier_dropout)

    def forward(self, emb1, emb2, context, memory=None):
        if memory is None or memory.ndim != 2 or memory.shape[0] == 0:
            raise ValueError("AttentionHead needs a non-empty memory of shape [tokens, hidden].")
        target = torch.stack((emb1, emb2), dim=0).unsqueeze(0)  # [1, 2, hidden]
        decoded = self.decoder(tgt=target, memory=memory.unsqueeze(0))
        return self.mlp(decoded.mean(dim=1).squeeze(0)).squeeze(-1)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _build_self_featured(cfg: ExperimentConfig, hidden_size: int) -> PairHead:
    return SelfFeaturedHead(hidden_size)


def _build_attention(cfg: ExperimentConfig, hidden_size: int) -> PairHead:
    return AttentionHead(
        hidden_size=hidden_size,
        num_heads=cfg.attn_num_heads,
        feedforward=cfg.attn_feedforward,
        num_layers=cfg.attn_num_layers,
        dropout=cfg.attn_dropout,
        classifier_dropout=cfg.attention_classifier_dropout,
    )


HEAD_REGISTRY = {
    "self_featured": _build_self_featured,
    "attention": _build_attention,
}


def build_head(cfg: ExperimentConfig, hidden_size: int) -> PairHead:
    return HEAD_REGISTRY[cfg.head](cfg, hidden_size)
