# Sieve and Sage

**Sieve and Sage: Efficient Distraction Filtering for Reliable RALM Abstention** (Findings of EMNLP 2026)

Jongbin Won, Sung Geun An, Jay-Yoon Lee · Seoul National University

[Paper](https://arxiv.org/abs/2609.35794) · [Project page](https://jongbin-kr.github.io/Sieve-and-Sage/) · [Poster](paper/poster.pdf)

![Sieve and Sage](paper/source/assets/sieve-and-sage.png)

Retrieval-augmented language models fail in two different ways: the retrieved documents can *distract* the model with conflicting evidence, or they can simply *not contain* the answer. Sieve and Sage handles the two cases separately.

- **Sieve**, a lightweight Longformer classifier, screens the retrieved documents and abstains early when they are distracting.
- **Sage**, an LLM fine-tuned with LoRA, answers from the remaining documents or abstains when the evidence is missing.

Because the cheap Sieve runs first, the LLM is called only for document sets worth answering from, and the abstention says *why* the system did not answer.

## Quick Start

```bash
git clone https://github.com/Jongbin-kr/Sieve-and-Sage.git && cd Sieve-and-Sage
conda create -n sieve-and-sage python=3.12 && conda activate sieve-and-sage
pip install -r requirements.txt
hf auth login        # Llama 3 models are gated: accept their licenses on the Hugging Face Hub first
```

Evaluate the released Sieve and Sage on the eight test sets of the paper (a CUDA GPU with 24 GB is enough):

```bash
python run_eval.py --setting all --out_dir results
```

Each test set writes its metrics to `results/<name>.json` and per-example outputs to `results/<name>.jsonl`. Use `--setting NQ-google` (or any other test set) to run one.

| Test set | System Acc. | Macro-F1 |
|---|---|---|
| NQ-google | 0.796 | 0.731 |
| NQ-wiki | 0.638 | 0.632 |
| WebQ | 0.578 | 0.562 |
| RealtimeQA | 0.802 | 0.734 |
| RAG-Bench | 0.368 | 0.375 |
| MedQA | 0.682 | 0.766 |
| BioASQ | 0.428 | 0.552 |
| AstroQA | 0.630 | 0.662 |

These are the Sieve and Sage results of the paper (Table 15). On an RTX PRO 6000, the GPU used for the paper, `run_eval.py` reproduces them exactly; other GPUs can differ slightly because of BF16 numerics.

## Training

```bash
# Sieve: general domain, then domain adaptation
python train_sieve.py --recipe nq --init allenai/longformer-base-4096
python train_sieve.py --recipe medqa --init runs/nq-longformer-base-4096/checkpoint-510
python train_sieve.py --recipe nq_legacy --init allenai/longformer-base-4096
python train_sieve.py --recipe astroqa --init runs/nq_legacy-longformer-base-4096/checkpoint-243

# Sage (LoRA)
python train_sage.py --recipe nq_llama --stop_at_step 660
python train_sage.py --recipe nq_med42 --stop_at_step 495
python train_sage.py --recipe nq_astrosage

# Evaluate your own models
python run_eval.py --setting NQ-google \
    --sieve_model runs/nq-longformer-base-4096/checkpoint-510 \
    --sage_adapter runs/nq_llama-Meta-Llama-3-8B-Instruct/checkpoint-660
```

Hyper-parameters, datasets and their Hub revisions are fixed in [`sieve_and_sage/recipes.py`](sieve_and_sage/recipes.py). Train on a single GPU. To try another Sieve backbone, pass it to `--init`; for another Sage base model, add an entry to `SAGE_RECIPES`.

## Released models

All checkpoints are on the Hugging Face Hub under [`SKIML-ICL`](https://huggingface.co/SKIML-ICL). Load the listed revision: it is the checkpoint used in the paper.

| Model | Hub id | Revision | Used for |
|---|---|---|---|
| Sieve | `SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification` | `21aff883` | general domain |
| Sieve | `SKIML-ICL/Med-CRNQ-longformer-base-4096-conflict_classification-CLS-Q_C` | `92ebcbd9` | MedQA, BioASQ |
| Sieve | `SKIML-ICL/Ast_ft-CRRAG_2e-5-longformer-base-4096-conflict_classification-conflict_classification` | `5c278ade` | AstroQA |
| Sage (on Llama-3-8B-Instruct) | `SKIML-ICL/unanswerable-8.8k-Meta-Llama-3-8B-Instruct-QA-QU_-0Q-0U-0C-random-lora` | `d6aab514` | general domain |
| Sage (on Llama3-Med42-8B) | `SKIML-ICL/MedLLama-Llama3-Med42-8B-QA-QU_-0Q-0U-0C-random-lora` | `9af31b87` | MedQA, BioASQ |
| Sage (on AstroSage-8B) | `SKIML-ICL/CRNQ-QA-QU_-AstroSage-8B-QA-QU_-0Q-0U-0C-random-lora` | `b0065088` | AstroQA |

`run_eval.py` loads these automatically. Full commit hashes are in `recipes.py`.

## Repository

```text
run_eval.py          evaluation on the paper's test sets
train_sieve.py       Sieve training
train_sage.py        Sage training
sieve_and_sage/      data, models, metrics and recipes
tests/               offline tests (python tests/test_offline.py)
docs/                reproduction notes
website/             project page
paper/               paper, poster and LaTeX source
```

[docs/REPRODUCTION.md](docs/REPRODUCTION.md) describes how the data and checkpoints were produced.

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

## License

The code is released under the [MIT License](LICENSE). The models and datasets build on Longformer, Llama 3, Med42, AstroSage and the resources cited in the paper; their own licenses apply.
