"""Training / evaluation loop, shared by all configurations."""
import random
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from config import ExperimentConfig
from data import RelationDocument, undersample_negatives
from losses import build_loss
from metrics import BinaryMetrics, DocumentTiming, search_best_threshold
from model import REModel
from utils import sync_device


@dataclass
class Predictions:
    probabilities: np.ndarray
    labels: np.ndarray
    timings: List[DocumentTiming]


@dataclass
class FitResult:
    best_dev: BinaryMetrics
    best_epoch: int
    total_training_time_s: float
    epochs_run: int


class Trainer:
    def __init__(self, cfg: ExperimentConfig, model: REModel, device: torch.device):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.criterion = build_loss(cfg)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": cfg.encoder_lr},
                {"params": model.classifier.parameters(), "lr": cfg.classifier_lr},
            ],
            weight_decay=cfg.weight_decay,
        )

    # ------------------------------------------------------------------
    # One training epoch
    # ------------------------------------------------------------------
    def _train_epoch(self, train_docs: List[RelationDocument]) -> float:
        """Train for one epoch and return the mean loss per training unit.

        A "unit" is one document (P1: many pairs) or one sample (P2: one pair).
        Gradients of `accumulation_steps` units are accumulated per optimizer step.
        """
        cfg = self.cfg
        self.model.train()

        # Negative undersampling is redone every epoch (training data only).
        units = []
        for doc in train_docs:
            reduced = undersample_negatives(doc, cfg.negative_drop_prob)
            if reduced is not None:
                units.append(reduced)
        random.shuffle(units)
        if not units:
            raise RuntimeError("No training examples remain after undersampling.")

        n_pairs = sum(len(u.pairs) for u in units)
        n_pos = sum(p.relation for u in units for p in u.pairs)
        print(f"Training units: {len(units)} | pairs: {n_pairs} (pos {n_pos}, neg {n_pairs - n_pos})")

        accum = cfg.accumulation_steps
        total_loss = 0.0
        self.optimizer.zero_grad(set_to_none=True)

        for step, doc in enumerate(units):
            logits, labels = self.model(doc)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            # Normalise by the real size of the group (the last one may be incomplete).
            group_start = (step // accum) * accum
            group_size = min(accum, len(units) - group_start)
            (loss / group_size).backward()

            is_last = step + 1 == len(units)
            if (step + 1) % accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            if (step + 1) % 25 == 0 or is_last:
                print(f"Training unit {step + 1}/{len(units)}", end="\r", flush=True)

        return total_loss / len(units)

    # ------------------------------------------------------------------
    # Inference (no negative undersampling)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, docs: List[RelationDocument], measure_time: bool = False) -> Predictions:
        self.model.eval()
        probabilities, labels, timings = [], [], []

        for idx, doc in enumerate(docs, start=1):
            if measure_time:
                logits, y, t = self.model(doc, return_timings=True)
                timings.append(DocumentTiming(doc.source_id, t["total"], t["pairs"]))
            else:
                logits, y = self.model(doc)
            if logits.numel() == 0:
                continue
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())

            if idx % 25 == 0 or idx == len(docs):
                print(f"Processed {idx}/{len(docs)}", end="\r", flush=True)

        return Predictions(
            np.asarray(probabilities, dtype=np.float32),
            np.asarray(labels, dtype=np.int8),
            timings,
        )

    # ------------------------------------------------------------------
    # Full training with early stopping on dev F1
    # ------------------------------------------------------------------
    def fit(self, train_docs: List[RelationDocument], dev_docs: List[RelationDocument]) -> FitResult:
        cfg = self.cfg
        best_dev, best_epoch, best_state = None, 0, None
        epochs_without_improvement = 0
        total_training_time = 0.0
        epochs_run = 0

        for epoch in range(1, cfg.max_epochs + 1):
            epochs_run = epoch
            print("\n" + "=" * 70 + f"\nEpoch {epoch}/{cfg.max_epochs}\n" + "=" * 70)

            sync_device(self.device)
            start = time.perf_counter()
            mean_loss = self._train_epoch(train_docs)
            sync_device(self.device)
            epoch_time = time.perf_counter() - start
            total_training_time += epoch_time
            print(f"\nTraining loss: {mean_loss:.4f} | epoch time: {epoch_time:.2f} s")

            dev = self.predict(dev_docs)
            epoch_best = search_best_threshold(dev.probabilities, dev.labels, cfg.thresholds)
            epoch_best.print("DEV RESULTS")

            if best_dev is None or epoch_best.f1 > best_dev.f1:
                best_dev, best_epoch = epoch_best, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_without_improvement = 0
                print(f">>> NEW BEST MODEL (F1 {best_dev.f1:.4f}, threshold {best_dev.threshold:.3f})")
            else:
                epochs_without_improvement += 1
                print(f"No improvement for {epochs_without_improvement} epoch(s).")
                if epochs_without_improvement >= cfg.early_stopping_patience:
                    print("Early stopping.")
                    break

        self.model.load_state_dict(best_state)  # restore the best checkpoint
        self.best_state = best_state
        return FitResult(best_dev, best_epoch, total_training_time, epochs_run)
