"""
Evaluate Sieve and Sage on the paper's test sets (Table 15).

    python run_eval.py --setting all                      # released checkpoints
    python run_eval.py --setting NQ-google --sieve_model <path or Hub id> --sage_adapter <path or Hub id>

Writes <out_dir>/<setting>.json (metrics) and <setting>.jsonl (per-example outputs).
"""

import argparse, json, logging, os
from typing import *

from sieve_and_sage.data import SimpleTokenizer, build_sieve_text, load_states_dataset
from sieve_and_sage.metrics import classify_output, sieve_metrics, system_metrics
from sieve_and_sage.recipes import EVAL_SETTINGS, get_sage_recipe
from sieve_and_sage.sage import chat_prompts, generate, load_sage_tokenizer
from sieve_and_sage.sieve import predict_p_conflict

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

TABLE10_THRESHOLDS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def evaluate(name: str, args: argparse.Namespace) -> Dict[str, Any]:
    setting, expected = EVAL_SETTINGS[name], EVAL_SETTINGS[name]["expected"]
    n_ctxs, tau = setting["data"]["n_ctxs"], setting["sieve"]["threshold"]

    ## 1. test set
    rows = [{"question": r["question"], "answers": list(r["answers"]), "state": r["answerable"],
             "source": list(r["answerable_prefix"]), "ctxs": r["ctxs"], "text": build_sieve_text(r, n_ctxs)}
            for r in load_states_dataset(setting["data"], split="test")]
    states = [r["state"] for r in rows]
    counts = {s: states.count(s) for s in ["answerable", "unanswerable", "conflict"]}

    ## 2. Sieve
    sieve = (args.sieve_model, args.sieve_revision) if args.sieve_model else (setting["sieve"]["checkpoint"], setting["sieve"]["revision"])
    p_conflict = predict_p_conflict([r["text"] for r in rows], *sieve)

    ## 3. Sage, on every example in test-set order as in the paper runs (batch padding affects greedy outputs)
    recipe = get_sage_recipe(setting["sage"]["recipe"])
    reference = recipe["reference"]
    sage = (args.sage_adapter, args.sage_revision) if args.sage_adapter else (reference["adapter"], reference["revision"])
    prompts = chat_prompts(rows, setting["sage"]["task"], n_ctxs, load_sage_tokenizer(recipe))
    outputs = generate(prompts, recipe, *sage, setting["sage"]["max_new_tokens"])

    ## 4. combine: the Sieve overrides the Sage unless P(answerable) >= tau
    tokenizer = SimpleTokenizer()
    for r, p, o in zip(rows, p_conflict, outputs):
        flagged = (1.0 - p) < tau
        r.update(p_conflict=p, sage_output=o, final_output="conflict" if flagged else o,
                 final_state="conflict" if flagged else classify_output(o, tokenizer))

    result = {"setting": name, "n": len(rows), "state_counts": counts, "sieve_model": sieve, "sage_adapter": sage,
              "system": system_metrics(rows), "sieve": sieve_metrics(states, p_conflict, tau),
              "sieve_thresholds": [sieve_metrics(states, p_conflict, t) for t in TABLE10_THRESHOLDS],
              "expected": expected,
              "test_set_ok": len(rows) == expected["n_total"] and counts == expected["states"]}
    if not args.sieve_model and not args.sage_adapter:
        paper = expected["paper_table15"]   # latency is not measured: this code runs the Sage on every example
        result["matches_paper"] = all(abs(result["system"][k] - v) <= (0 if isinstance(v, int) else 5e-4)
                                      for k, v in paper.items() if k != "latency_ms")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f: json.dump(result, f, indent=2)
    with open(os.path.join(args.out_dir, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("ctxs", "text")}, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Sieve and Sage on the paper's test sets")
    parser.add_argument("--setting", type=str, default="all", choices=list(EVAL_SETTINGS) + ["all"])
    parser.add_argument("--sieve_model", type=str, default=None, help="Default: the paper Sieve of the setting")
    parser.add_argument("--sieve_revision", type=str, default=None)
    parser.add_argument("--sage_adapter", type=str, default=None, help="Default: the paper Sage of the setting")
    parser.add_argument("--sage_revision", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    for name in (EVAL_SETTINGS if args.setting == "all" else [args.setting]):
        r = evaluate(name, args)
        logging.info(f"{name:11s} n={r['n']:5d} test_set_ok={r['test_set_ok']} SysAcc={r['system']['system_accuracy']:.3f} "
                     f"MacroF1={r['system']['macro_f1']:.3f} SieveMacroF1={r['sieve']['macro_f1']:.3f} "
                     f"matches_paper={r.get('matches_paper', 'n/a')}")
