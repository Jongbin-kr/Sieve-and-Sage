"""
Offline checks of the core logic (no network, no GPU).
Run: python tests/test_offline.py   (or: pytest tests/)
"""

# Standard library
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Local imports
from sieve_and_sage.recipes import SIEVE_RECIPES, EVAL_SETTINGS, SAGE_RECIPES, get_sage_recipe
from sieve_and_sage.metrics import classify_output, sieve_metrics, system_metrics
from sieve_and_sage.data import (SimpleTokenizer, has_answer, normalize_question, determine_answerable,
                        _replace_one_ctx_keeping_answerable, build_sieve_text, sieve_label, build_sage_messages)


def ctx(text: str, hasanswer: bool, nli: str) -> dict:
    return {"text": text, "hasanswer": hasanswer, "nli": nli}


ANS = ctx("Paris is the capital of France.", True, "entailment")
IRR = ctx("Bananas are yellow.", False, "neutral")
UNC = ctx("Paris is big.", True, "neutral")


def test_has_answer() -> None:
    tok = SimpleTokenizer()
    assert has_answer(["Paris"], "The capital is paris.", tok)        # case-insensitive token match
    assert not has_answer(["Par"], "The capital is Paris.", tok)      # no partial-token match
    assert has_answer(["New York"], "in new york city", tok)


def test_normalize_question() -> None:
    assert normalize_question("Who wrote Hamlet") == "who wrote Hamlet?"
    assert normalize_question("When?") == "when?"


def test_determine_answerable() -> None:
    assert determine_answerable([ANS, IRR, IRR, IRR, IRR]) == "answerable"
    assert determine_answerable([IRR] * 5) == "unanswerable"
    assert determine_answerable([UNC, IRR, IRR, IRR, IRR]) == "uncertain"


def test_conflict_replacement_keeps_evidence() -> None:
    conflict = ctx("Lyon is the capital of France.", False, "contradiction")
    out = _replace_one_ctx_keeping_answerable([ANS, IRR, IRR, IRR, IRR], conflict, n_ctxs=5)
    assert out is not None and len(out) == 5 and conflict in out
    assert ANS in out                                                  # the only evidence must survive
    assert out == _replace_one_ctx_keeping_answerable([ANS, IRR, IRR, IRR, IRR], conflict, n_ctxs=5)  # deterministic
    assert _replace_one_ctx_keeping_answerable([IRR] * 5, conflict, n_ctxs=5) is None


def test_sieve_text_format() -> None:
    row = {"question": "What is the capital of France", "ctxs": [ANS, IRR, IRR, IRR, IRR, IRR]}
    text = build_sieve_text(row, n_ctxs=5)
    assert text == ("####\nDocuments:\n- Paris is the capital of France.\n" + "- Bananas are yellow.\n" * 4
                    + "Question: what is the capital of France?")


def test_labels() -> None:
    assert sieve_label("answerable") == sieve_label("unanswerable") == "answerable"
    assert sieve_label("conflict") == "conflict"


def test_recipes_consistent() -> None:
    for name, recipe in SIEVE_RECIPES.items():
        n_ans, n_unans, n_confl = recipe["args"]["randomly_sample"]
        assert recipe["expected_counts"]["train"] == {"answerable": n_ans, "conflict": n_confl}, name
        assert n_unans == 0, name
        assert recipe["init_from"] in (None, *SIEVE_RECIPES), name
    for name, setting in EVAL_SETTINGS.items():
        assert setting["sieve"]["revision"], f"{name}: Sieve revision must be pinned"
        assert setting["data"]["dataset_revision"], f"{name}: dataset revision must be pinned"



def test_sage_messages() -> None:
    row = {"question": "What is the capital of France", "answers": ["Paris"], "answerable": "answerable",
           "ctxs": [ANS, IRR, IRR, IRR, IRR]}
    msgs = build_sage_messages(row, "unanswerable_qa", with_answer=True)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[1]["content"].endswith("Question: what is the capital of France?\nAnswer:")
    assert msgs[2]["content"] == "Paris"
    assert build_sage_messages({**row, "answerable": "unanswerable"}, "unanswerable_qa", with_answer=True)[2]["content"] == "unanswerable"
    assert "'conflict'" in build_sage_messages(row, "unanswerable_conflict_qa")[0]["content"]


def test_sage_recipes_pinned() -> None:
    for name in SAGE_RECIPES:
        r = get_sage_recipe(name)
        assert r["base_revision"] and r["reference"]["revision"] and r["data"]["dataset_revision"], name
        assert 0 < r["reference"]["selected_step"] <= r["reference"]["total_steps"], name
    for name, setting in EVAL_SETTINGS.items():
        assert setting["sage"]["recipe"] in SAGE_RECIPES, name


def test_sieve_metrics() -> None:
    m = sieve_metrics(["conflict", "conflict", "answerable", "unanswerable"], [0.9, 0.1, 0.5, 0.0])
    assert (m["TPR"], m["FNR"], m["FPR"], m["TNR"], m["macro_f1"]) == (0.5, 0.5, 0.5, 0.5, 0.5)


def test_system_metrics() -> None:
    tok = SimpleTokenizer()
    assert [classify_output(t, tok) for t in ["Unanswerable.", "conflict", "Paris"]] == ["unanswerable", "conflict", "answerable"]
    rows = [{"answers": ["Paris"], "state": "answerable", "final_output": "in Paris", "final_state": "answerable"},
            {"answers": ["Paris"], "state": "conflict", "final_output": "Paris", "final_state": "answerable"}]
    m = system_metrics(rows)
    assert (m["system_accuracy"], m["coverage"], m["selective_accuracy"]) == (0.5, 1.0, 1.0)
    assert (m["correct_answer"], m["incorrect_answer"], m["correct_abstention"], m["incorrect_abstention"]) == (1, 1, 0, 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
