"""
Train a Sage (LoRA SFT) with a paper recipe. Settings are read from the
released adapters.

Examples:
    # reproduce the general-domain Sage up to the step used in the paper (keeps the 6-epoch LR schedule)
    python train_sage.py --recipe nq_llama --stop_at_step 660 --output_dir runs

    # AstroQA Sage (31 epochs, the paper used the last one)
    python train_sage.py --recipe nq_astrosage --output_dir runs

Checkpoints: <output_dir>/<recipe>-<model>/checkpoint-<step> (LoRA adapters).
"""

# Standard library
import argparse, logging, os
from typing import *

# Third-party libraries
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, DataCollatorForLanguageModeling, TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

# Local imports
from sieve_and_sage.recipes import SAGE_RECIPES, get_sage_recipe
from sieve_and_sage.sage import load_sage_tokenizer, sft_texts


logging.basicConfig(level=logging.INFO, format='\n[%(levelname)s] (%(asctime)s) %(message)s\n', datefmt='%Y-%m-%d %H:%M')


class StopAtStep(TrainerCallback):
    """Stop after a given optimizer step without changing the LR schedule of the full run."""
    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True
        return control


def train(args: argparse.Namespace) -> str:
    recipe = get_sage_recipe(args.recipe)
    if args.seed is not None: recipe["seed"] = args.seed
    tokenizer = load_sage_tokenizer(recipe)
    tokenizer.pad_token = tokenizer.eos_token

    ## 1. data (identical to the paper runs; checked against the training logs)
    train_texts = sft_texts(recipe, "train", tokenizer)
    valid_texts = sft_texts(recipe, "validation", tokenizer)
    expected = recipe["expected_counts"]
    assert (len(train_texts), len(valid_texts)) == (expected["train"], expected["validation"]), "training data differs from the paper run"
    if args.dry_run:
        train_texts, valid_texts = train_texts[:32], valid_texts[:8]
    logging.info(f"train {len(train_texts)}, validation {len(valid_texts)} examples\nFirst training text:\n{train_texts[0]}")

    ## 2. model + LoRA (SFTTrainer creates the adapter before it seeds, so seed here; the paper runs did not)
    set_seed(recipe["seed"])
    model = AutoModelForCausalLM.from_pretrained(recipe["base_model"], revision=recipe["base_revision"], device_map="auto",
                                                 torch_dtype=torch.bfloat16, use_cache=False, attn_implementation="sdpa")
    model.enable_input_require_grads()
    peft_config = LoraConfig(r=recipe["lora_r"], lora_alpha=recipe["lora_alpha"], lora_dropout=recipe["lora_dropout"],
                             bias="none", task_type="CAUSAL_LM")

    run_name = f"{args.recipe}-{recipe['base_model'].rstrip('/').split('/')[-1]}"
    output_dir = os.path.join(args.output_dir, run_name)
    save = {"save_strategy": "epoch", "eval_strategy": "epoch"} if recipe["save"] == "epoch" else \
           {"save_strategy": "steps", "save_steps": 0.2, "eval_strategy": "steps", "eval_steps": 0.2}

    ## 3. optimisation: values read from training_args.bin of the released adapters
    config = SFTConfig(
        output_dir=output_dir, seed=recipe["seed"], dataset_text_field="text", max_length=recipe["max_length"],
        per_device_train_batch_size=recipe["batch_size"], per_device_eval_batch_size=recipe["batch_size"],
        gradient_accumulation_steps=recipe["accumulation_steps"], eval_accumulation_steps=recipe["accumulation_steps"],
        num_train_epochs=1 if args.dry_run else recipe["epochs"], max_steps=2 if args.dry_run else -1,
        optim="paged_adamw_32bit", learning_rate=recipe["lr"], warmup_ratio=recipe["warmup_ratio"],
        bf16=recipe["bf16"], gradient_checkpointing=True, logging_strategy="steps", logging_steps=1,
        report_to=[], **save,
    )
    trainer = SFTTrainer(
        model=model, args=config, peft_config=peft_config, processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),   # loss on the whole text, as in the paper runs
        train_dataset=Dataset.from_dict({"text": train_texts}), eval_dataset=Dataset.from_dict({"text": valid_texts}),
        callbacks=[StopAtStep(args.stop_at_step)] if args.stop_at_step else None,
    )
    trainer.train()
    logging.info(f"Saved adapters under {output_dir}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Sage (LoRA SFT) with a paper recipe")
    parser.add_argument("--recipe", type=str, required=True, choices=list(SAGE_RECIPES))
    parser.add_argument("--output_dir", type=str, default="runs")
    parser.add_argument("--stop_at_step", type=int, default=None, help="e.g. 660 for nq_llama, 495 for nq_med42 (paper checkpoints)")
    parser.add_argument("--seed", type=int, default=None, help="Default: 42. Also seeds the data sampling/shuffle.")
    parser.add_argument("--dry_run", action="store_true", help="32 examples, 2 optimizer steps")
    train(parser.parse_args())
