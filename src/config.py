"""Experiment configuration.

Every experiment in the project is fully described by one `ExperimentConfig`:
    paradigm : 1 (one forward pass per document) or 2 (one forward pass per concept pair)
    head     : "self_featured" or "attention"
    encoder  : "pubmedbert", "biolinkbert" or "bioclinical_modernbert"

This module only contains plain data (no torch / transformers imports), so it is
cheap to import and easy to validate.
"""
import os
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Encoder registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EncoderSpec:
    """Static description of a pretrained encoder."""
    hf_name: str               # name on the HuggingFace hub
    use_sliding_window: bool   # False -> the whole abstract is encoded in a single pass


ENCODER_SPECS = {
    "pubmedbert": EncoderSpec(
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", True),
    "biolinkbert": EncoderSpec("michiyasunaga/BioLinkBERT-base", True),
    "bioclinical_modernbert": EncoderSpec(
        "thomas-sounack/BioClinical-ModernBERT-base", False),
}

PARADIGMS = (1, 2)
HEADS = ("self_featured", "attention")
LOSSES = ("bce", "focal")


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    # --- what to run -------------------------------------------------------
    paradigm: int = 2
    head: str = "self_featured"
    encoder: str = "biolinkbert"
    seed: int = 42

    # --- paths -------------------------------------------------------------
    data_dir: str = "data/biored/processed"
    output_dir: str = "runs"
    save_checkpoint: bool = True

    # --- optimisation ------------------------------------------------------
    max_epochs: int = 40
    encoder_lr: float = 1e-5
    classifier_lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # None -> paradigm-specific default (see the properties below)
    grad_accum_steps: Optional[int] = None
    patience: Optional[int] = None

    # --- class imbalance ---------------------------------------------------
    negative_drop_prob: float = 0.80   # probability of discarding a negative pair in training
    loss: str = "bce"                  # "bce" or "focal"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # --- threshold search on the dev set ------------------------------------
    threshold_min: float = 0.20
    threshold_max: float = 0.85
    threshold_step: float = 0.025

    # --- sliding window (only for encoders with use_sliding_window=True) -----
    window_size: int = 512
    stride: int = 192
    # --- long-context encoders (use_sliding_window=False) --------------------
    max_length: int = 8192

    # --- attention head ------------------------------------------------------
    attn_num_heads: int = 8
    attn_feedforward: int = 2048
    attn_num_layers: int = 1
    attn_dropout: float = 0.1
    # None -> paradigm-specific default (0.1 for P1, 0.0 for P2, as in the original scripts)
    attn_classifier_dropout: Optional[float] = None

    # --- misc --------------------------------------------------------------
    print_pair_positions: bool = False  # print the per-pair-position timing table (P1)

    def __post_init__(self):
        if self.paradigm not in PARADIGMS:
            raise ValueError(f"paradigm must be one of {PARADIGMS}")
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if self.encoder not in ENCODER_SPECS:
            raise ValueError(f"encoder must be one of {tuple(ENCODER_SPECS)}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        if not 0.0 <= self.negative_drop_prob <= 1.0:
            raise ValueError("negative_drop_prob must be in [0, 1]")
        if self.window_size - 2 - self.stride <= 0:
            raise ValueError("stride must be smaller than window_size - 2")

    # --- values that fall back to paradigm-specific defaults ------------------
    @property
    def accumulation_steps(self) -> int:
        """Number of training units (documents in P1, samples in P2) per optimizer step."""
        if self.grad_accum_steps is not None:
            return self.grad_accum_steps
        return 1 if self.paradigm == 1 else 8

    @property
    def early_stopping_patience(self) -> int:
        if self.patience is not None:
            return self.patience
        # Original scripts: P1 self-featured used 7, every other setup used 10.
        return 7 if (self.paradigm == 1 and self.head == "self_featured") else 10

    @property
    def attention_classifier_dropout(self) -> float:
        if self.attn_classifier_dropout is not None:
            return self.attn_classifier_dropout
        return 0.1 if self.paradigm == 1 else 0.0

    # --- derived helpers ----------------------------------------------------
    @property
    def encoder_spec(self) -> EncoderSpec:
        return ENCODER_SPECS[self.encoder]

    @property
    def thresholds(self) -> np.ndarray:
        return np.arange(self.threshold_min, self.threshold_max + 1e-3, self.threshold_step)

    @property
    def run_name(self) -> str:
        return f"p{self.paradigm}_{self.head}_{self.encoder}_{self.loss}_seed{self.seed}"

    @property
    def run_dir(self) -> str:
        return os.path.join(self.output_dir, self.run_name)

    def data_file(self, split: str) -> str:
        """Path of the processed JSON file of a split ("train", "dev" or "test")."""
        suffix = "marked" if self.paradigm == 1 else "per_concept_pair"
        return os.path.join(self.data_dir, f"{split}_{suffix}.JSON")

    def to_dict(self) -> dict:
        return asdict(self)
