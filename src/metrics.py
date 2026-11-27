"""Classification metrics, threshold search and timing statistics."""
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


@dataclass
class BinaryMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int

    def as_dict(self) -> dict:
        return asdict(self)

    def print(self, title: str) -> None:
        print(f"\n{title}")
        print(f"F1        : {self.f1:.4f}")
        print(f"Precision : {self.precision:.4f}")
        print(f"Recall    : {self.recall:.4f}")
        print(f"Threshold : {self.threshold:.3f}")
        print(f"TP / FP / FN / TN : {self.tp} / {self.fp} / {self.fn} / {self.tn}")


def evaluate_at_threshold(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> BinaryMetrics:
    predictions = (probabilities >= threshold).astype(np.int8)
    return BinaryMetrics(
        threshold=float(threshold),
        precision=float(precision_score(labels, predictions, zero_division=0)),
        recall=float(recall_score(labels, predictions, zero_division=0)),
        f1=float(f1_score(labels, predictions, zero_division=0)),
        tp=int(np.sum((predictions == 1) & (labels == 1))),
        fp=int(np.sum((predictions == 1) & (labels == 0))),
        fn=int(np.sum((predictions == 0) & (labels == 1))),
        tn=int(np.sum((predictions == 0) & (labels == 0))),
    )


def search_best_threshold(probabilities, labels, thresholds) -> BinaryMetrics:
    """Threshold with the highest F1 (first one wins on ties)."""
    best = None
    for threshold in thresholds:
        result = evaluate_at_threshold(probabilities, labels, threshold)
        if best is None or result.f1 > best.f1:
            best = result
    return best


@dataclass
class DocumentTiming:
    source_id: str       # abstract the timing belongs to
    total: float         # seconds for the whole forward pass
    pairs: List[float]   # seconds per pair (pairs[0] includes the encoder, see model.py)


def summarize_timings(timings: List[DocumentTiming]) -> Dict[str, object]:
    """Timing statistics in seconds.

    Timings of samples from the same abstract (paradigm 2) are summed, so
    "per document" always means "per original abstract" in both paradigms.
    """
    per_abstract = defaultdict(float)
    for t in timings:
        per_abstract[t.source_id] += t.total

    first_pair = [t.pairs[0] for t in timings if t.pairs]
    later_pairs = [x for t in timings for x in t.pairs[1:]]

    longest = max((len(t.pairs) for t in timings), default=0)
    per_position = [
        float(np.mean([t.pairs[i] for t in timings if len(t.pairs) > i])) for i in range(longest)
    ]

    return {
        "total_inference_s": float(sum(per_abstract.values())),
        "num_abstracts": len(per_abstract),
        "avg_per_abstract_s": float(np.mean(list(per_abstract.values()))) if per_abstract else 0.0,
        "avg_per_forward_pass_s": float(np.mean([t.total for t in timings])) if timings else 0.0,
        "avg_first_pair_s": float(np.mean(first_pair)) if first_pair else 0.0,   # startup cost
        "avg_later_pair_s": float(np.mean(later_pairs)) if later_pairs else 0.0,
        "avg_per_pair_position_s": per_position,
    }


def print_timing_summary(summary: Dict[str, object], show_positions: bool = False) -> None:
    print("\n" + "=" * 70)
    print("INFERENCE TIMING RESULTS")
    print("=" * 70)
    print(f"Total inference time        : {summary['total_inference_s']:.4f} s")
    print(f"Abstracts                   : {summary['num_abstracts']}")
    print(f"Avg time per abstract       : {summary['avg_per_abstract_s'] * 1000:.3f} ms")
    print(f"Avg time per forward pass   : {summary['avg_per_forward_pass_s'] * 1000:.3f} ms")
    print(f"Avg first pair (incl. encoder): {summary['avg_first_pair_s'] * 1000:.3f} ms")
    print(f"Avg later pairs             : {summary['avg_later_pair_s'] * 1000:.3f} ms")
    if show_positions:
        print("\nAverage time per concept-pair position (first includes encoder):")
        for i, seconds in enumerate(summary["avg_per_pair_position_s"], start=1):
            print(f"Pair {i:3d}: {seconds * 1000:.3f} ms")
