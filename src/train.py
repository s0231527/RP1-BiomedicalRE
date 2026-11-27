"""Command line entry point.

Examples (run from the repository root):

  # Paradigm 2, self-featured, BioLinkBERT, three seeds
  python src/train.py --paradigm 2 --head self_featured --encoder biolinkbert --seeds 42 123 456

  # Paradigm 1, attention-based, PubMedBERT
  python src/train.py --paradigm 1 --head attention --encoder pubmedbert

  # Paradigm 2, self-featured, BioClinical-ModernBERT (no sliding window)
  python src/train.py --paradigm 2 --head self_featured --encoder bioclinical_modernbert

  # Focal loss experiment
  python src/train.py --paradigm 2 --loss focal --focal-alpha 0.75
"""
import argparse
import json
import os
from dataclasses import replace

import numpy as np
import torch

from config import ENCODER_SPECS, HEADS, LOSSES, ExperimentConfig
from data import load_documents, print_dataset_statistics
from metrics import evaluate_at_threshold, print_timing_summary, summarize_timings
from model import REModel
from trainer import Trainer
from utils import get_device, set_seed


def run_experiment(cfg: ExperimentConfig) -> dict:
    """Train one configuration, evaluate it on the test set and save the results."""
    print("\n" + "#" * 70)
    print(f"RUN: {cfg.run_name}")
    print("#" * 70)

    set_seed(cfg.seed)
    device = get_device()
    print(f"Using device: {device}")

    # --- data ---------------------------------------------------------------
    train_docs = load_documents(cfg.data_file("train"), cfg.paradigm)
    dev_docs = load_documents(cfg.data_file("dev"), cfg.paradigm)
    print_dataset_statistics("TRAIN", train_docs)
    print_dataset_statistics("DEV", dev_docs)

    # --- model + training -------------------------------------------------------
    model = REModel(cfg).to(device)
    trainer = Trainer(cfg, model, device)
    fit = trainer.fit(train_docs, dev_docs)

    print("\n" + "=" * 70 + "\nTRAINING FINISHED\n" + "=" * 70)
    print(f"Best dev F1: {fit.best_dev.f1:.4f} (epoch {fit.best_epoch}, "
          f"threshold {fit.best_dev.threshold:.3f})")
    print(f"Total training time: {fit.total_training_time_s:.2f} s "
          f"({fit.total_training_time_s / 60:.2f} min)")

    # --- test: dev threshold is used without further tuning ---------------------
    test_docs = load_documents(cfg.data_file("test"), cfg.paradigm)
    print_dataset_statistics("TEST", test_docs)
    predictions = trainer.predict(test_docs, measure_time=True)
    test = evaluate_at_threshold(predictions.probabilities, predictions.labels, fit.best_dev.threshold)
    test.print("TEST RESULTS")

    timing = summarize_timings(predictions.timings)
    print_timing_summary(timing, show_positions=cfg.print_pair_positions)

    # --- save ---------------------------------------------------------------------
    os.makedirs(cfg.run_dir, exist_ok=True)
    results = {
        "config": cfg.to_dict(),
        "best_epoch": fit.best_epoch,
        "epochs_run": fit.epochs_run,
        "train_time_min": fit.total_training_time_s / 60,
        "dev": fit.best_dev.as_dict(),
        "test": test.as_dict(),
        "timing": timing,
    }
    with open(os.path.join(cfg.run_dir, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    if cfg.save_checkpoint:
        torch.save(trainer.best_state, os.path.join(cfg.run_dir, "best_model.pt"))
        print(f"Checkpoint saved to {cfg.run_dir}")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Biomedical relation extraction on BioRED")
    p.add_argument("--paradigm", type=int, choices=[1, 2], default=2,
                   help="1 = one forward pass per document, 2 = one per concept pair")
    p.add_argument("--head", choices=HEADS, default="self_featured")
    p.add_argument("--encoder", choices=list(ENCODER_SPECS), default="biolinkbert")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--data-dir", default="data/biored/processed")
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--no-save-checkpoint", action="store_true")

    p.add_argument("--loss", choices=LOSSES, default="bce")
    p.add_argument("--focal-alpha", type=float, default=0.25)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--negative-drop-prob", type=float, default=0.80,
                   help="use 0 to keep all negative pairs")

    # Optional overrides: left unset, the paradigm-specific defaults of config.py apply.
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--grad-accum-steps", type=int)
    p.add_argument("--encoder-lr", type=float)
    p.add_argument("--classifier-lr", type=float)
    p.add_argument("--print-pair-positions", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    overrides = {
        "max_epochs": args.max_epochs, "patience": args.patience,
        "grad_accum_steps": args.grad_accum_steps,
        "encoder_lr": args.encoder_lr, "classifier_lr": args.classifier_lr,
    }
    base = ExperimentConfig(
        paradigm=args.paradigm, head=args.head, encoder=args.encoder,
        data_dir=args.data_dir, output_dir=args.output_dir,
        save_checkpoint=not args.no_save_checkpoint,
        loss=args.loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,
        negative_drop_prob=args.negative_drop_prob,
        print_pair_positions=args.print_pair_positions,
        **{k: v for k, v in overrides.items() if v is not None},
    )

    all_results = [run_experiment(replace(base, seed=seed)) for seed in args.seeds]

    if len(all_results) > 1:
        print("\n" + "=" * 70 + "\nSUMMARY OVER SEEDS (test)\n" + "=" * 70)
        for key in ("precision", "recall", "f1"):
            values = [r["test"][key] * 100 for r in all_results]
            print(f"{key:9s}: {np.mean(values):.2f} +- {np.std(values):.2f}")


if __name__ == "__main__":
    main()
