"""
Sage helpers shared by train_sage.py and run_eval.py: tokenizer / chat template, SFT text, and
generation with the settings of the paper runs.
"""

# Standard library
import gc, logging
from typing import *

# Third-party libraries
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Local imports
from .data import build_sage_messages, load_states_dataset


def load_sage_tokenizer(recipe: Dict[str, Any]):
    tokenizer = AutoTokenizer.from_pretrained(recipe["base_model"], revision=recipe["base_revision"])
    if recipe.get("chat_template_from"):
        repo, revision = recipe["chat_template_from"]
        tokenizer.chat_template = AutoTokenizer.from_pretrained(repo, revision=revision).chat_template
    return tokenizer


def sft_texts(recipe: Dict[str, Any], split: str, tokenizer) -> List[str]:
    """Full chat (system, user, assistant answer) as one string per example, in training order."""
    cfg = {**recipe["data"], "n_ctxs": recipe["n_ctxs"], "seed": recipe["seed"]}
    dataset = load_states_dataset(cfg, split=split)
    return [tokenizer.apply_chat_template(build_sage_messages(row, recipe["task"], recipe["n_ctxs"], with_answer=True),
                                          add_generation_prompt=False, tokenize=False) for row in dataset]


def chat_prompts(rows: List[Dict], task: str, n_ctxs: int, tokenizer) -> List[str]:
    return [tokenizer.apply_chat_template(build_sage_messages(r, task, n_ctxs), add_generation_prompt=True, tokenize=False)
            for r in rows]


@torch.no_grad()
def generate(prompts: List[str], recipe: Dict[str, Any], adapter: str, adapter_revision: Optional[str],
             max_new_tokens: int = 10, batch_size: int = 8) -> List[str]:
    """Greedy decoding, bf16 weights, left padding, batch 8, inputs truncated to 2048 tokens (as in the paper runs)."""
    torch.manual_seed(recipe["seed"])
    tokenizer = AutoTokenizer.from_pretrained(recipe["base_model"], revision=recipe["base_revision"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(recipe["base_model"], revision=recipe["base_revision"],
                                                 device_map="auto", torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision)
    model.eval()

    outputs = []
    for i in range(0, len(prompts), batch_size):
        # NOTE(original): prompts already start with <|begin_of_text|>; the tokenizer adds it again, as in the paper runs.
        encoded = [tokenizer(p, truncation=True, max_length=2048) for p in prompts[i:i + batch_size]]
        batch = tokenizer.pad(encoded, padding=True, return_tensors="pt").to(model.device)
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        outputs += [tokenizer.decode(seq, skip_special_tokens=True).strip() for seq in out[:, batch["input_ids"].shape[1]:]]
        if (i // batch_size) % 50 == 0:
            logging.info(f"Sage {min(i + batch_size, len(prompts))}/{len(prompts)}")

    del model
    torch.cuda.empty_cache(); gc.collect()
    return outputs
