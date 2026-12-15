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

# Turn off Hugging Face "hub kernels" (they cause API rate-limit errors)
os.environ.setdefault("USE_HUB_KERNELS", "0")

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
SPLIT_SEED = 1234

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
    p.add_argument("--label_col", default="label")

    # Training settings (the same for both methods)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=None, help="Default: 2e-5 full, 2e-4 lora")
    p.add_argument("--max_samples", type=int, default=None, help="Use fewer samples for a quick test")

    # LoRA settings
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)

    # Logging and file paths
    p.add_argument("--report_to", default="tensorboard", help="tensorboard, wandb, or none")
    p.add_argument("--split_dir", default="data/splits")
    p.add_argument("--results_csv", default="results/results.csv")

    return p.parse_args()

# ----------------------------------------------------------------------
# 2. Data: create the 70/15/15 split once, then reuse it
# ----------------------------------------------------------------------
def get_splits(args):
    # If the split already exists, load it (so every run uses the SAME data)
    if os.path.isdir(args.split_dir):
        print(f"[data] loading saved split from {args.split_dir}")
        return load_from_disk(args.split_dir)

    print(f"[data] Creating new 70/15/15 split from {args.dataset}")
    raw = load_dataset(args.dataset)

    # Merge all original splits, so we control the split ourselves
    full = concatenate_datasets([raw[s] for s in raw.keys()])
    full = full.shuffle(seed=SPLIT_SEED)

    # Optional: use fewer rows for a quick test
    if args.max_samples:
        full = full.select(range(min(args.max_samples, len(full))))

    # First cut: 70% train, 30% left over
    first = full.train_test_split(test_size=0.30, seed=SPLIT_SEED)
    # Second cut: split the 30% in half -> 15% validation, 15% test
    second = first["test"].train_test_split(test_size=0.50, seed=SPLIT_SEED)

    splits = DatasetDict(
        train=first["train"],
        validation=second["train"],
        test=second["test"],
    )

    splits.save_to_disk(args.split_dir)
    for name, ds in splits.items():
        print(f"[data] {name}: {len(ds)} rows")

    return splits

# ----------------------------------------------------------------------
# 3. Model: full fine-tuning or LoRA
# ----------------------------------------------------------------------
def build_model(args, num_labels):
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels
    )
    if args.method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        model= get_peft_model(model, config)
    return model

def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy" : accuracy_score(labels, preds),
        "f1_macro" : f1_score(labels, preds, average="macro")
    }

# ----------------------------------------------------------------------
# 4. Inference latency: 1 sample at a time, after a warm-up
# ----------------------------------------------------------------------
@torch.no_grad()
def measure_latency_ms(model, tokenizer, texts, max_length, n=200, warmup=20):
    model.eval()
    device = next(model.parameters()).device
    texts = texts[:n + warmup]
    times = []
    for i, text in enumerate(texts):
        inputs = tokenizer(
            text, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times) if times else float("nan"))

# ----------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------
def main():
    args = parse_args()
    lr = args.lr or DEFAULT_LR[args.method]
    set_seed(args.seed)

    splits = get_splits(args)
    num_labels = len(set(splits["train"][args.label_col]))

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tokenizer(batch[args.text_col], truncation=True, max_length=args.max_length)

    tokenized = splits.map(tokenize, batched=True)
    if args.label_col != "labels":
        tokenized = tokenized.rename_column(args.label_col, "labels")

    model = build_model(args, num_labels)
    trainable, total = count_params(model)
    print(f"[model] Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16

    run_name = f"{args.method}_seed{args.seed}"
    training_args = TrainingArguments(
        output_dir=f"outputs/{run_name}",
        run_name=run_name,
        learning_rate=lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        bf16=use_bf16,
        fp16=use_fp16,
        seed=args.seed,
        report_to=args.report_to,
    )

    trainer = Trainer (
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    #  ---- Train (measure time and peak VGAM) ----
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    train_time_min = (time.perf_counter() - start) / 60
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3 if use_cuda else 0.0

    # ---- Final test (only once, on the best checkpoint) ----
    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    latency_ms = measure_latency_ms(
        trainer.model, tokenizer, splits["test"][args.text_col], args.max_length
    )

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": args.method,
        "seed": args.seed,
        "model": args.model,
        "dataset": args.dataset,
        "learning_rate": lr,
        "epochs": args.epochs,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "test_accuracy": round(test_metrics["test_accuracy"], 4),
        "test_f1_macro": round(test_metrics["test_f1_macro"], 4),
        "train_time_min": round(train_time_min, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "latency_ms": round(latency_ms, 2),
    }

    os.makedirs(os.path.dirname(args.results_csv), exist_ok=True)
    new_file = not os.path.exists(args.results_csv)
    with open(args.results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    
    print("\n===== RESULT =====")
    for k, v in row.items():
        print(f"{k:>18}: {v}")
    print(f"Saved to {args.results_csv}")

if __name__ == "__main__":
    main()