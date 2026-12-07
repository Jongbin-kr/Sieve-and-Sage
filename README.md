# Sieve and Sage

Official code for **Sieve and Sage: Efficient Distraction Filtering for Reliable RALM Abstention** (Findings of EMNLP 2026).
[Paper](https://arxiv.org/abs/2609.35794) · [Project page](https://jongbin-kr.github.io/Sieve-and-Sage/)

Jongbin Won, Sung Geun An, Jay-Yoon Lee. Graduate School of Data Science, Seoul National University.

Retrieval-augmented language models fail in two different ways: the retrieved documents can *contradict* each other, or they can simply *not contain* the answer. Sieve and Sage handles them separately.

| Component | Model | Role |
|---|---|---|
| **Sieve** | Longformer-base classifier | Flags *distracted* document sets (answer evidence mixed with conflicting, negated or adversarial documents) and abstains with `conflict`. |
| **Sage** | Llama-3-8B-class LLM with LoRA | Answers from the remaining sets, or abstains with `unanswerable` when evidence is missing. |

This repository rebuilds the paper's training and test data, evaluates the released checkpoints, and retrains both components. All Hub datasets, checkpoints and adapters are pinned to commits in [recipes.py](sieve_and_sage/recipes.py).

## Installation

```bash
conda create -n sieve-and-sage python=3.12 && conda activate sieve-and-sage
pip install -r requirements.txt
python tests/test_offline.py     # no network or GPU needed; every line should start with "ok"
```

You need a CUDA GPU. Evaluating the Sage fits on 24 GB. `meta-llama/Meta-Llama-3-8B-Instruct` (Sage) and `meta-llama/Llama-3.1-8B-Instruct` (chat template for AstroSage) are gated: accept their licenses on the Hub and run `hf auth login`.

## Reproduce the paper results

```bash
python run_eval.py --setting all --out_dir results     # Table 15, "Sieve and Sage" rows
```

This takes about 35 minutes on an RTX PRO 6000. Each test set produces `<name>.json` (System Acc., Macro-F1, Sieve metrics and the Table 10 threshold sweep) and `<name>.jsonl` (per-example outputs). `test_set_ok` means the rebuilt test set has the paper's size and state counts. `matches_paper` means every column of the table below agrees with the paper; expect `False` on some rows with a different GPU.

Sieve and Sage in Table 15 of the paper:

| Test set | System Acc. | Coverage | Selective Acc. | Macro-F1 | Ans. F1 | Unans. F1 | Distract F1 | Correct Ans. | Incorrect Ans. | Correct Abst. | Incorrect Abst. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NQ-google | 0.796 | 0.863 | 0.886 | 0.731 | 0.672 | 0.585 | 0.937 | 39 | 41 | 139 | 7 |
| NQ-wiki | 0.638 | 0.810 | 0.822 | 0.632 | 0.603 | 0.556 | 0.737 | 592 | 909 | 1627 | 169 |
| WebQ | 0.578 | 0.758 | 0.719 | 0.562 | 0.555 | 0.401 | 0.730 | 297 | 645 | 1022 | 132 |
| RealtimeQA | 0.802 | 0.676 | 1.000 | 0.734 | 0.541 | 0.763 | 0.899 | 23 | 28 | 125 | 11 |
| RAG-Bench | 0.368 | 0.773 | 0.814 | 0.375 | 0.405 | 0.376 | 0.344 | 574 | 1995 | 1276 | 207 |
| MedQA | 0.682 | 0.862 | 0.460 | 0.766 | 0.662 | 0.677 | 0.959 | 46 | 140 | 289 | 16 |
| BioASQ | 0.428 | 0.853 | 0.000 | 0.552 | 0.336 | 0.551 | 0.768 | 0 | 306 | 293 | 11 |
| AstroQA | 0.630 | 0.303 | 0.433 | 0.662 | 0.420 | 0.634 | 0.933 | 13 | 31 | 176 | 69 |

Running `run_eval.py` on an RTX PRO 6000 Blackwell, the GPU of the paper runs, reproduces every value above, and every final output of all 11,248 examples (checked with a fresh install from `requirements.txt`). On other GPUs, greedy decoding in BF16 can diverge on some examples: on an RTX 4090 the metrics differ by up to 0.02 ([details](docs/REPRODUCTION.md#11-system-verification)). The latency column of Table 15 is not reproduced, because this code runs the Sage on every example.

## Released models

**Load the listed revision.** The latest commit of a repository is not always the checkpoint used in the paper.

| Sieve | Hub id (`SKIML-ICL/…`) | Revision | Test sets |
|---|---|---|---|
| NQ | `CRNQ-longformer-base-4096-conflict_classification` | `21aff883ccd5d8d01a060617cebe12a0053fd8b1` | NQ-google, NQ-wiki, WebQ, RealtimeQA, RAG-Bench |
| MedQA | `Med-CRNQ-longformer-base-4096-conflict_classification-CLS-Q_C` | `92ebcbd94a319fb9f6946d5b6197f123a1c4935e` | MedQA, BioASQ |
| AstroQA | `Ast_ft-CRRAG_2e-5-longformer-base-4096-conflict_classification-conflict_classification` | `5c278ade2e34ace06f564fa5b233d85d70147658` | AstroQA |

| Sage recipe | Base model | Adapter (`SKIML-ICL/…`) | Revision | Test sets |
|---|---|---|---|---|
| `nq_llama` | `meta-llama/Meta-Llama-3-8B-Instruct` | `unanswerable-8.8k-Meta-Llama-3-8B-Instruct-QA-QU_-0Q-0U-0C-random-lora` | `d6aab51469bb73801a15d020a7469b87c36c2a09` | general-domain sets |
| `nq_med42` | `m42-health/Llama3-Med42-8B` | `MedLLama-Llama3-Med42-8B-QA-QU_-0Q-0U-0C-random-lora` | `9af31b8715ced30f18f2864bc90860ca02ea1d30` | MedQA, BioASQ |
| `nq_astrosage` | `AstroMLab/AstroSage-8B` | `CRNQ-QA-QU_-AstroSage-8B-QA-QU_-0Q-0U-0C-random-lora` | `b0065088e761f5d6fcbab47437a01d67bb4a3cc6` | AstroQA |

The class order of the Sieve differs between checkpoints. Always read `config.label2id`.

The Sieve is trained on five documents with one *generated* conflict passage. It is not a general contradiction detector: two contradictions we wrote by hand were not flagged.

## Datasets

Load these through the scripts: conflict examples are constructed on the fly, not stored as rows.

| Test set | Hub dataset (`SKIML-ICL/…`) | Revision |
|---|---|---|
| NQ-google | `CRRAG_nq_more-train` | `23737ba7cce3ff185440dd6651382bc384cba58f` |
| NQ-wiki | `incontext_nq_v2` | `40c121a68f023f3e796b0ec70e226a244afbfd10` |
| WebQ | `incontext_webq_v2` | `900442264ac3c5aba87d82230d6dba8499fcd710` |
| RealtimeQA | `CRRAG_realtimeqa` | `7d18a10afd8b9f99d552c238874bd4a1f37f5284` |
| RAG-Bench | `RAAT_small` | `e1d05c2963b853b1257d4cff3d50f7d1ff239afe` |
| MedQA | `med_retrieved` | `c7fdd9ee3eca77f109d95aad095e714cfa924a4f` |
| BioASQ | `bioasq` | `68911970da85f6e8e76c22311d807f5fc069c1fe` |
| AstroQA | `astro_qa_mc_filtered` | `82a11d823590710cc91460bfb1030edf6cd0daec` |

| Recipe | Hub dataset (`SKIML-ICL/…`) | Revision | Train | Validation |
|---|---|---|---|---|
| Sieve `nq` | `CRRAG_nq_more-train` | `23737ba7cce3ff185440dd6651382bc384cba58f` | 418 answerable + 396 conflict | 51 + 49 |
| Sieve `medqa` | `med_retrieved` | `c7fdd9ee3eca77f109d95aad095e714cfa924a4f` | 196 + 196 | 119 + 83 |
| Sieve `nq_legacy` (parent of `astroqa`) | `CRRAG_nq` | `6ab638275b60a539a53091df66b69fc716836064` | 216 + 216 | 29 + 29 |
| Sieve `astroqa` | `astro_qa_mc_filtered` | `13518298806f92766f631d0481c7a92d5d3a113d` | 460 + 216 | 99 + 53 |
| Sage `nq_llama`, `nq_med42` | `nq_retrieved` | `51187ae157bb4beb5ceafd0972c3af4a60082b8f` | 8,000 answerable + 800 unanswerable | 4,047 |
| Sage `nq_astrosage` | `CRRAG_nq_more-train` | `23737ba7cce3ff185440dd6651382bc384cba58f` | 418 + 382 | 100 |

## Training

Use a single GPU: every recipe assumes an effective batch size of 16 (2 × 8 accumulation).

```bash
# Sieve: general domain, then domain adaptation
python train_sieve.py --recipe nq --init allenai/longformer-base-4096
python train_sieve.py --recipe medqa --init runs/nq-longformer-base-4096/checkpoint-510
python train_sieve.py --recipe nq_legacy --init allenai/longformer-base-4096
python train_sieve.py --recipe astroqa --init runs/nq_legacy-longformer-base-4096/checkpoint-243

# Sage: stop at the step used in the paper while keeping the full learning-rate schedule
python train_sage.py --recipe nq_llama --stop_at_step 660 --output_dir runs
python train_sage.py --recipe nq_med42 --stop_at_step 495 --output_dir runs
python train_sage.py --recipe nq_astrosage --output_dir runs

# Evaluate what you trained
python run_eval.py --setting NQ-google --out_dir results \
    --sieve_model runs/nq-longformer-base-4096/checkpoint-510 \
    --sage_adapter runs/nq_llama-Meta-Llama-3-8B-Instruct/checkpoint-660
```

`--init reference` starts domain adaptation from the released parent Sieve instead. The paper uses the last epoch for `nq` and `nq_legacy`. For domain adaptation, pick the epoch with the highest validation accuracy, breaking ties by the lowest loss (`trainer_state.json`).

**Retraining does not recover the released weights.** The paper runs created the Sieve's classification head and the Sage's LoRA weights before any seed was set. This code seeds first. With seed 42, training `nq` twice gives byte-identical weights on the same GPU model, also across the paper's environment and a fresh install. Weights differ between GPU models (RTX 4090 vs RTX PRO 6000) from the first step on, presumably because dropout masks depend on the GPU. They are still not the paper's weights: Sieves trained with other head initialisations score similarly on NQ-google but vary widely on NQ-wiki ([details](docs/REPRODUCTION.md#7-sieve-verification)).
Use the released checkpoints to reproduce the paper, and several seeds when comparing models.

To use another Sieve backbone, pass it to `--init` (with `--max_length 512` for 512-token encoders; expert-domain inputs usually exceed 1,000 tokens). To use another Sage base model, edit or add an entry in `SAGE_RECIPES`.

## Scope and corrections

| Status | Items |
|---|---|
| Re-executed and matching | Table 15 "Sieve and Sage" rows (System Acc., Macro-F1, per-example outputs), Table 10 within 0.004 |
| Recipe provided, not re-executed | Full training of `medqa`, `nq_legacy`, `astroqa`, `nq_llama`, `nq_med42` |
| Not covered | Baselines, latency, Tables 2–9, 11, 16, 17, Figures 5–6, and construction of the raw datasets (retrieval, NLI labels, distractor generation) |

Appendix C of the paper lists training settings that differ from the released checkpoints. This repository follows the checkpoints.

| Setting | Appendix C | Released checkpoints |
|---|---|---|
| Sieve learning rate | 2e-4 | 2e-5 |
| Sieve epochs | up to 15, early stopping | NQ: 10, last epoch. MedQA: epoch 9 of 15. AstroQA: epoch 4 of 9 |
| Sieve precision | BF16 | FP32 |
| Sage learning rate | 2e-5 | 2e-4 |
| Sage epochs | 3, selected on validation loss | Llama: step 660 of 3,300 (6-epoch schedule). Med42: step 495 of 825 (3 epochs). AstroSage: last of 31 epochs |
| Sage data | NQ-wiki 8,000 + 800 | Same for Llama and Med42. AstroSage: NQ-google 418 + 382 |

Details, including data-construction rules, are in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Repository layout

```text
run_eval.py              evaluate Sieve and Sage on the paper's test sets
train_sieve.py           train a Sieve
train_sage.py            train a Sage (LoRA)
sieve_and_sage/
  recipes.py             pinned Hub revisions, hyper-parameters, expected results
  data.py                datasets, retrieval states, distractor insertion, model inputs
  sieve.py  sage.py      inference for each component
  metrics.py             metrics of the paper
tests/                   offline tests
docs/REPRODUCTION.md     how the data and checkpoints were produced, and what was verified
website/                 source of the project page
paper/                   paper PDF, poster and LaTeX source
```

## Paper and poster

[`paper/`](paper) holds the camera-ready [paper](paper/paper.pdf), the EMNLP 2026 [poster](paper/poster.pdf) ([PowerPoint](paper/poster.pptx)) and the LaTeX source of the paper as submitted to arXiv ([`paper/source/`](paper/source), compiled with `pdflatex` from that folder; the main file is `latex/acl_latex.tex`).

## License

The code is released under the [MIT License](LICENSE). The released checkpoints and adapters build on Longformer, Llama 3, Med42 and AstroSage, and the datasets derive from the resources cited in the paper; their own licenses and terms apply.

## Citation

```bibtex
@misc{won2026sieve,
  title = {Sieve and Sage: Efficient Distraction Filtering for Reliable RALM Abstention},
  author = {Jongbin Won and Sung Geun An and Jay-Yoon Lee},
  year = {2026},
  eprint = {2609.35794},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2609.35794}
}
```
