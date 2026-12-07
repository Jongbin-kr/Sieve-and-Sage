"""
Train a Sieve with a paper recipe.

    python train_sieve.py --recipe nq --init allenai/longformer-base-4096 --output_dir runs
    python train_sieve.py --recipe medqa --init reference --output_dir runs    # from the released parent Sieve

Every epoch is saved to <output_dir>/<recipe>-<init>/checkpoint-<step>; validation metrics are in trainer_state.json.
"""

import argparse, logging, os
from collections import Counter
from typing import *

from datasets import Dataset
from sklearn.metrics import accuracy_score
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, Trainer, TrainingArguments, set_seed,
)

from sieve_and_sage.recipes import SIEVE_RECIPES, get_sieve_config, get_sieve_recipe
from sieve_and_sage.sieve import sieve_records

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def train(args: argparse.Namespace) -> None:
    recipe, cfg = get_sieve_recipe(args.recipe), get_sieve_config(args.recipe)
    cfg["seed"] = args.seed

    model_name, revision, parent_labels = args.init, args.revision, {}
    if args.init == "reference":
        if recipe["init_from"] is None:
            raise ValueError(f"Recipe {args.recipe} starts from a backbone, e.g. --init allenai/longformer-base-4096")
        parent = get_sieve_recipe(recipe["init_from"])["reference"]
        model_name, revision = parent["checkpoint"], parent["revision"]
    else:
        parent_labels = AutoConfig.from_pretrained(model_name, revision=revision).label2id

    ## 1. data
    if args.dry_run: cfg["randomly_sample"] = [8, 0, 8]
    records = {split: sieve_records(cfg, split, limit=50 if args.dry_run else None) for split in ["train", "validation"]}
    counts = {split: dict(Counter(r["label"] for r in rs)) for split, rs in records.items()}
    logging.info(f"{counts}")
    if not args.dry_run:
        assert counts == recipe["expected_counts"], f"data differs from the paper run {recipe['expected_counts']}"

    ## 2. model. The paper runs did not seed before this point, so their classification head was initialised at random.
    set_seed(cfg["seed"])
    order = recipe["reference"]["label_order"]   # class order of the released checkpoint
    label2id = dict(parent_labels) if set(parent_labels) == set(order) else {label: i for i, label in enumerate(order)}
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=revision, num_labels=2, label2id=label2id, id2label={i: label for label, i in label2id.items()})

    def encode(split: str) -> Dataset:
        ds = Dataset.from_list([{"text": r["text"], "label": label2id[r["label"]]} for r in records[split]])
        return ds.map(lambda b: tokenizer(b["text"], padding=True, truncation=args.max_length is not None,
                                          max_length=args.max_length), batched=True)

    ## 3. training
    trainer = Trainer(
        model=model, processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        train_dataset=encode("train"), eval_dataset=encode("validation"),
        compute_metrics=lambda p: {"accuracy": accuracy_score(p.label_ids, p.predictions.argmax(-1))},
        args=TrainingArguments(
            output_dir=os.path.join(args.output_dir, f"{args.recipe}-{model_name.rstrip('/').split('/')[-1]}"),
            seed=cfg["seed"], num_train_epochs=cfg["epochs"], learning_rate=cfg["lr"], warmup_ratio=0.05,
            optim="paged_adamw_32bit", per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["accumulation_steps"],
            eval_accumulation_steps=cfg["accumulation_steps"], eval_strategy="epoch", save_strategy="epoch",
            logging_steps=1, report_to=[],
        ),
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Sieve with a paper recipe")
    parser.add_argument("--recipe", type=str, required=True, choices=list(SIEVE_RECIPES))
    parser.add_argument("--init", type=str, required=True, help="Backbone, stage-1 Sieve, or `reference` (released parent Sieve)")
    parser.add_argument("--revision", type=str, default=None, help="Hub revision of --init")
    parser.add_argument("--output_dir", type=str, default="runs")
    parser.add_argument("--max_length", type=int, default=None, help="Truncate inputs, e.g. 512. Default: no truncation, as in the paper")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="50 rows per split, 16 training examples")
    train(parser.parse_args())
