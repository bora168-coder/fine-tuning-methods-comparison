"""
run_experiment.py
Train ONE method with ONE seed, test it, and save the results.

Methods:
    full = Full fine-tuning (Control / Baseline)
    lora = LoRA fine-tuning (Experimental)
"""

import argparse
import csv
import os
import time
from datetime import datetime

import numpy as np 
import torch 
from datasets import DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Standard learning rate for each method
DEFAULT_LR = {"full": 2e-5, "lora": 2e-4}

# Fixed seed for the data split. Never change it between runs.
SPLITS_SEED = 1234

# ----------------------------------------------------------------------
# 1. Arguments (settings from the terminal)
# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Full fine-tuning vs LoRA comparison")

    # Main choices
    p.add_argument("--method", choices=["full", "lora"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="FacebookAI/roberta-base")
    p.add_argument("--dataset", default="cornell-movie-review-data/rotten_tomatoes")
    p.add_argument("--text_col", default="text")
    p.add_argument("--label-col", default="label")

    # Training settings (the same for both methods)
    p.add_argument("--max_lenght", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="Defualt: 2e-5 full, 2e-4 lora")
    p.add_argument("--max_samples", type=int, default=None, help="Use fewer samples for a quick test")

    # LoRA settings
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)

    # Logging and file paths
    p.add_argument("--report_to", default="tensorboard", help="tensorboard, wandb, or none")
    p.add_argument("--split_dir", default="data/splits")
    p.add_argument("--results_csv", defualt="results/results.csv")

    return p.parse_args()

# ----------------------------------------------------------------------
# 2. Data: create the 70/15/15 split once, then reuse it
# ----------------------------------------------------------------------
def get_splits(args):
    # If the split already exists, load it (so every run uses the SAME data)
    if os.path.isdir(args.split.dir):
        print(f"[data] loading saved split from {args.split_dir}")
        return loading_from_disk(args.split_dir)

    print(f"[data] Creating new 70/15/15 split from {args.dataset}")
    raw = load_dataset(args.dataset)

    # Merge all original splits, so we control the split ourselves
    full = concatenate_databases([raw[s] for s in raw.keys()])
    full = full.shuffle(seed=SPLIT_SEED)

    # Optional: use fewer rows for a quick test
    if args.max_samples:
        full = full.select(range(min(args.max_samples, len(full))))

    # First cut: 70% train, 30% left over
    first = full.train_test_split(test_size=0.30, seed=SPLIT_SEED)
    # Second cut: split the 30% in half -> 15% validation, 15% test
    second = first["test"].train_test_split(test_size=0.50, seed=SPLIT_SEED)

    splits = DatasetDict(
        train=first["train"]
        validation=second["train"]
        test=second["test"]
    )

    splits.save_to_disk(args.split_dir)
    for name, ds in splits.items():
        print(f"[data] {name}: {len(ds)} rows")

    return splits