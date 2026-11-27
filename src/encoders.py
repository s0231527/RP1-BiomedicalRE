"""Document encoders.

Both encoder families return the same `EncodedDocument`, so everything downstream
(concept pooling, heads, model) is independent of how the text was encoded:

    SlidingWindowEncoder : PubMedBERT / BioLinkBERT (512 tokens)
                           -> W overlapping windows  -> embeddings [W, 512, H]
    LongContextEncoder   : BioClinical-ModernBERT (8192 tokens)
                           -> a single window        -> embeddings [1, L, H]

To add a new encoder: register it in `config.ENCODER_SPECS` and, if it needs
different tokenization logic, subclass `DocumentEncoder` and implement `_tokenize`.
"""
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from config import ExperimentConfig


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------
@dataclass
class EncodedDocument:
    """Contextual token embeddings of one document.

    embeddings: [num_windows, seq_len, hidden]  (on the model device)
    offsets   : [num_windows, seq_len, 2]       character span of each token (CPU).
                Special tokens and padding have span (0, 0) and are ignored everywhere.
    """
    embeddings: torch.Tensor
    offsets: torch.Tensor

    @property
    def num_windows(self) -> int:
        return self.embeddings.shape[0]

    def cls_embeddings(self, window_ids: Sequence[int]) -> torch.Tensor:
        """[CLS] embedding of the requested windows, shape [len(window_ids), hidden]."""
        return self.embeddings[list(window_ids), 0]

    def build_memory(self, window_ids: Sequence[int]) -> torch.Tensor:
        """All real tokens of the given windows as one sequence [num_tokens, hidden].

        Overlapping windows contain the same token several times; tokens are
        de-duplicated by their character span and sorted by document position.
        """
        first_occurrence = {}  # (char_begin, char_end) -> (window, token index)
        for window in window_ids:
            for token_idx, (begin, end) in enumerate(self.offsets[window].tolist()):
                if begin != end:  # skip special tokens / padding
                    first_occurrence.setdefault((begin, end), (window, token_idx))

        if not first_occurrence:
            raise RuntimeError("No document tokens available to build the attention memory.")

        ordered = [first_occurrence[key] for key in sorted(first_occurrence)]
        windows = torch.tensor([w for w, _ in ordered], device=self.embeddings.device)
        tokens = torch.tensor([t for _, t in ordered], device=self.embeddings.device)
        return self.embeddings[windows, tokens]


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
class DocumentEncoder(nn.Module):
    """Wraps a HuggingFace encoder + tokenizer. Subclasses decide how to tokenize."""

    def __init__(self, hf_name: str):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
        self.backbone = AutoModel.from_pretrained(hf_name)
        self.hidden_size = self.backbone.config.hidden_size

    def _tokenize(self, passage: str, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (input_ids, attention_mask, offsets), each with a leading window dimension."""
        raise NotImplementedError

    def forward(self, passage: str) -> EncodedDocument:
        device = next(self.backbone.parameters()).device
        input_ids, attention_mask, offsets = self._tokenize(passage, device)
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return EncodedDocument(embeddings=hidden, offsets=offsets)


def make_sliding_windows(
    token_ids: List[int],
    token_offsets: List[Tuple[int, int]],
    cls_id: int,
    sep_id: int,
    pad_id: int,
    window_size: int,
    stride: int,
):
    """Split a token sequence into overlapping, padded windows of `window_size` tokens.

    Each window is [CLS] + content + [SEP] + padding. Consecutive windows start
    `window_size - 2 - stride` tokens apart, i.e. they overlap by `stride` tokens.
    """
    content_size = window_size - 2
    step = content_size - stride
    if step <= 0:
        raise ValueError("stride must be smaller than window_size - 2.")

    ids_windows, mask_windows, offset_windows = [], [], []
    start = 0
    while start < len(token_ids):
        end = min(start + content_size, len(token_ids))
        ids = [cls_id] + token_ids[start:end] + [sep_id]
        offsets = [(0, 0)] + token_offsets[start:end] + [(0, 0)]
        mask = [1] * len(ids)

        padding = window_size - len(ids)
        ids += [pad_id] * padding
        offsets += [(0, 0)] * padding
        mask += [0] * padding

        ids_windows.append(ids)
        mask_windows.append(mask)
        offset_windows.append(offsets)
        start += step
    return ids_windows, mask_windows, offset_windows


class SlidingWindowEncoder(DocumentEncoder):
    """512-token encoders: the passage is split into overlapping windows, all
    windows are encoded in one batched forward pass."""

    def __init__(self, hf_name: str, window_size: int, stride: int):
        super().__init__(hf_name)
        self.window_size = window_size
        self.stride = stride

    def _tokenize(self, passage, device):
        features = self.tokenizer(
            passage,
            return_offsets_mapping=True,
            add_special_tokens=False,  # special tokens are added per window
            truncation=False,
        )
        if not features["input_ids"]:
            raise ValueError("The passage contains no tokens.")

        ids, masks, offsets = make_sliding_windows(
            features["input_ids"],
            features["offset_mapping"],
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
            self.window_size,
            self.stride,
        )
        return (
            torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.long, device=device),
            torch.tensor(offsets, dtype=torch.long),  # offsets stay on the CPU
        )


class LongContextEncoder(DocumentEncoder):
    """Long-context encoders (e.g. ModernBERT, 8192 tokens): the whole passage fits
    in one window, so no sliding window is needed."""

    def __init__(self, hf_name: str, max_length: int):
        super().__init__(hf_name)
        self.max_length = max_length

    def _tokenize(self, passage, device):
        features = self.tokenizer(
            passage,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return (
            features["input_ids"].to(device),
            features["attention_mask"].to(device),
            features["offset_mapping"].long(),  # [1, seq_len, 2]
        )


def build_encoder(cfg: ExperimentConfig) -> DocumentEncoder:
    spec = cfg.encoder_spec
    if spec.use_sliding_window:
        return SlidingWindowEncoder(spec.hf_name, cfg.window_size, cfg.stride)
    return LongContextEncoder(spec.hf_name, cfg.max_length)
