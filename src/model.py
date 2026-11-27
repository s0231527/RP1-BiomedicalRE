"""The relation extraction model.

One class covers all configurations. For every document it
  1. encodes the passage ONCE (sliding window or long context),
  2. pools one embedding per concept (mean over tokens -> mentions -> windows),
  3. classifies every candidate pair with the chosen head.

Paradigm 1 vs. 2 is purely a data matter: in P1 a document carries many pairs, in
P2 every document carries exactly one pair (see data.py). The model code is shared.
"""
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from config import ExperimentConfig
from data import Mention, RelationDocument
from encoders import EncodedDocument, build_encoder
from heads import build_head
from utils import sync_device


def pool_concept(
    encoded: EncodedDocument, mentions: List[Mention]
) -> Tuple[Optional[torch.Tensor], List[int]]:
    """Embedding of one concept = mean over windows of mean over mentions of mean over tokens.

    Returns (embedding or None, windows in which the concept occurs).
    """
    window_embeddings, windows_with_concept = [], []

    for window in range(encoded.num_windows):
        offsets = encoded.offsets[window]
        is_real_token = offsets[:, 0] != offsets[:, 1]  # excludes [CLS], [SEP], padding

        mention_embeddings = []
        for mention in mentions:
            begin, end = mention.offset, mention.offset + mention.length
            # A token belongs to the mention if their character spans overlap.
            mask = is_real_token & (offsets[:, 0] < end) & (offsets[:, 1] > begin)
            if mask.any():
                tokens = encoded.embeddings[window][mask.to(encoded.embeddings.device)]
                mention_embeddings.append(tokens.mean(dim=0))

        if mention_embeddings:
            window_embeddings.append(torch.stack(mention_embeddings).mean(dim=0))
            windows_with_concept.append(window)

    if not window_embeddings:
        return None, []
    return torch.stack(window_embeddings).mean(dim=0), windows_with_concept


def relevant_windows_for_pair(windows1: List[int], windows2: List[int]) -> List[int]:
    """Windows containing both concepts; if there are none, the windows containing either."""
    shared = sorted(set(windows1) & set(windows2))
    return shared if shared else sorted(set(windows1) | set(windows2))


class REModel(nn.Module):
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.encoder = build_encoder(cfg)
        self.classifier = build_head(cfg, self.encoder.hidden_size)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _now(self, measure: bool) -> float:
        """Current time; synchronizes CUDA first, but only when timings are requested."""
        if measure:
            sync_device(self.device)
        return time.perf_counter()

    def forward(self, doc: RelationDocument, return_timings: bool = False):
        """
        Returns (logits [n_pairs], labels [n_pairs]) or, with return_timings=True,
        (logits, labels, {"total": seconds, "pairs": [seconds per pair]}).

        Timing convention: pairs[0] also contains tokenization, encoding and concept
        pooling (the "startup cost"); pairs[1:] are the pure per-pair classification times.
        """
        t_start = self._now(return_timings)

        # 1. Encode the passage once.
        encoded = self.encoder(doc.passage)

        # 2. Pool an embedding for every concept that occurs in a pair.
        needed = {c for pair in doc.pairs for c in (pair.entity1, pair.entity2)}
        concept_embedding: Dict[str, torch.Tensor] = {}
        concept_windows: Dict[str, List[int]] = {}
        for concept_id in needed:
            embedding, windows = pool_concept(encoded, doc.concepts[concept_id])
            if embedding is None:
                raise RuntimeError(
                    f"No token embeddings found for concept {concept_id}. Its mention "
                    "offsets may not match the passage, or lie beyond the encoder's max length."
                )
            concept_embedding[concept_id] = embedding
            concept_windows[concept_id] = windows

        startup_time = self._now(return_timings) - t_start

        # 3. Classify every candidate pair.
        logits, labels, pair_times = [], [], []
        for pair in doc.pairs:
            t_pair = self._now(return_timings)

            windows = relevant_windows_for_pair(
                concept_windows[pair.entity1], concept_windows[pair.entity2]
            )
            context = encoded.cls_embeddings(windows).mean(dim=0)
            memory = encoded.build_memory(windows) if self.classifier.requires_memory else None

            logit = self.classifier(
                concept_embedding[pair.entity1], concept_embedding[pair.entity2], context, memory
            )
            logits.append(logit)
            labels.append(pair.relation)

            pair_time = self._now(return_timings) - t_pair
            pair_times.append(pair_time + (startup_time if not pair_times else 0.0))

        logits_tensor = torch.stack(logits) if logits else torch.empty(0, device=self.device)
        labels_tensor = torch.tensor(labels, dtype=torch.float, device=self.device)

        if return_timings:
            total = self._now(True) - t_start
            return logits_tensor, labels_tensor, {"total": total, "pairs": pair_times}
        return logits_tensor, labels_tensor
