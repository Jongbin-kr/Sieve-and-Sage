"""Sieve inference and training records."""

import gc
from typing import *

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import build_sieve_text, load_states_dataset, sieve_label


def sieve_records(cfg: Dict[str, Any], split: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
    """Training records (text, label) in training order."""
    return [{"text": build_sieve_text(row, cfg["n_ctxs"]), "label": sieve_label(row["answerable"])}
            for row in load_states_dataset(cfg, split=split, limit=limit)]


@torch.no_grad()
def predict_p_conflict(texts: List[str], model_name: str, revision: Optional[str] = None,
                       batch_size: int = 32) -> List[float]:
    """P(conflict) per document set, with the same batching and truncation as the paper runs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    max_length = min(4096, tokenizer.model_max_length, getattr(model.config, "max_position_embeddings", 4096))
    answerable_idx = model.config.label2id["answerable"]   # the class order differs between checkpoints

    p_conflict = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        logits = model(**batch.to(device)).logits
        p_conflict += (1.0 - torch.softmax(logits.float(), dim=-1)[:, answerable_idx]).cpu().tolist()

    del model
    gc.collect(); torch.cuda.empty_cache()
    return p_conflict
