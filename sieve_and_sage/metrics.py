"""Metrics of the paper."""

from typing import *

from sklearn.metrics import precision_recall_fscore_support

from .data import SimpleTokenizer, has_answer


def sieve_metrics(states: List[str], p_conflict: List[float], tau: float = 0.5) -> Dict[str, float]:
    """Distraction detection as in Table 10. Positive class: distracted (conflict, negated, adversarial) sets."""
    y_true = [s == "conflict" for s in states]
    y_pred = [p >= tau for p in p_conflict]
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum(not t and p for t, p in zip(y_true, y_pred))
    n_pos, n_neg = sum(y_true), len(y_true) - sum(y_true)
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[True, False], zero_division=0)
    tpr, fpr = tp / max(n_pos, 1), fp / max(n_neg, 1)
    return {"tau": tau, "macro_f1": float(f1.mean()), "TPR": tpr, "TNR": 1 - fpr, "FPR": fpr, "FNR": 1 - tpr}


def classify_output(text: str, tokenizer: SimpleTokenizer) -> str:
    """Retrieval state implied by a Sage output."""
    if has_answer(["unanswerable"], text, tokenizer) or has_answer(["I don't know"], text, tokenizer): return "unanswerable"
    if has_answer(["conflict"], text, tokenizer): return "conflict"
    return "answerable"


def system_metrics(rows: List[Dict]) -> Dict[str, float]:
    """
    The columns of Table 15.
    system_accuracy: share of final outputs containing the label (an answer, 'unanswerable', or 'conflict').
    coverage / selective_accuracy: share of S_ans that is answered / correct among those answered.
    macro_f1: mean F1 over the predicted states {answerable, unanswerable, conflict}.
    correct/incorrect answer and abstention: counts of answered / abstained examples, by whether that was right.
    """
    tokenizer = SimpleTokenizer()
    correct = [has_answer(r["answers"] if r["state"] == "answerable" else [r["state"]], r["final_output"], tokenizer) for r in rows]
    answered = [r["final_state"] == "answerable" for r in rows]
    gold = [r["state"] == "answerable" for r in rows]
    _, _, f1, _ = precision_recall_fscore_support([r["state"] for r in rows], [r["final_state"] for r in rows],
                                                  labels=["answerable", "unanswerable", "conflict"], zero_division=0)
    answered_gold = sum(a and g for a, g in zip(answered, gold))
    correct_answer = sum(a and g and c for a, g, c in zip(answered, gold, correct))
    return {"system_accuracy": sum(correct) / len(correct),
            "coverage": answered_gold / max(sum(gold), 1), "selective_accuracy": correct_answer / max(answered_gold, 1),
            "macro_f1": float(f1.mean()), "f1_answerable": float(f1[0]), "f1_unanswerable": float(f1[1]), "f1_distract": float(f1[2]),
            "correct_answer": correct_answer, "incorrect_answer": sum(answered) - correct_answer,
            "correct_abstention": sum(not a and not g for a, g in zip(answered, gold)),
            "incorrect_abstention": sum(not a and g for a, g in zip(answered, gold))}
