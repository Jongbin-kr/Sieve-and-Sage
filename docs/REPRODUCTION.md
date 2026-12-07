# Reproduction notes

How the paper's data, checkpoints and results were produced, and what was verified. Values come from launch scripts, training logs, W&B records and the `training_args.bin` / `config.json` files of the released checkpoints, not from the paper text. Usage is in the [README](../README.md).

## 1. Sieve task

Binary classification of a question with its top-5 documents: `answerable` (S_ans) or `conflict` (S_conflict). Unanswerable sets are not used for training; at test time they should pass the Sieve.

Input text, without document titles or a system instruction:

```text
####
Documents:
- {document 1}
...
- {document 5}
Question: {question, first letter lower-cased, ending with "?"}
```

The loss is a two-logit softmax cross-entropy, equivalent to the sigmoid BCE in the paper. A set is distracted when `P(conflict) >= 0.5`. Read the class index from `config.label2id`.

## 2. Data construction

Each document has `hasanswer` (contains an answer string) and `nli` (against an LLM-written reference sentence). The state of a top-5 set is

- `answerable` if any document has `hasanswer` and entailment,
- `unanswerable` if all five have neither,
- `uncertain` otherwise.

`load_states_dataset` applies these steps to every split:

1. Keep rows listed in `filter_answerability`. The base set is the answerable and unanswerable rows.
2. `augment_to_answerable`: replace one document of an uncertain set with the gold passage.
3. `augment_to_unanswerable`: keep only documents of an uncertain set that leave it unanswerable.
4. `augment_to_conflict`: replace one document of an answerable set with a conflict passage, such that the other four remain answerable. The position is deterministic (seed 42).
5. Test sets only: the same replacement with adversarial and negated passages. All three kinds count as distracted.
6. Train only: keep the first N examples per class (`randomly_sample` is a historical name) and shuffle with seed 42. `nq_llama` predates this and uses `random.sample` (`"sampling": "legacy_random"`).

Quirks of the paper code are kept and marked `NOTE(original)`. For example, the validity filter for negated passages has no effect. Fixing them would change the test sets.

## 3. Sieve recipes

| Recipe | Initialised from | Epochs | Epoch used | Used for |
|---|---|---|---|---|
| `nq` | Longformer | 10 | 10 (last) | general-domain sets |
| `medqa` | `nq` | 15 | 9 | MedQA, BioASQ |
| `nq_legacy` | Longformer | 9 | 9 (last) | parent of `astroqa`; DeBERTa and RoBERTa rows of Table 11 |
| `astroqa` | `nq_legacy` | 9 | 4 | AstroQA, Table 10 |

Hub repositories contain one commit per pushed epoch ("Training in progress, epoch N").

## 4. Sieve hyper-parameters

Read from `training_args.bin` of the released checkpoints: `paged_adamw_32bit`, learning rate 2e-5 with linear decay, warmup ratio 0.05, weight decay 0, per-device batch 2 with 8 accumulation steps on one GPU, FP32, seed 42, no best-model loading. Training inputs are not truncated. The paper runs used transformers 4.55–4.56; this code was verified with 4.57.6.

## 5. Checkpoint selection

- `nq`: last epoch. Validation accuracy was 0.99 from epoch 4; the lowest loss was at epoch 7.
- `astroqa`: epoch 4, best in both validation loss and accuracy.
- `medqa`: epoch 9. Epochs 9–15 all reach accuracy 1.0 with near-identical loss; the lowest loss was at epoch 10.

For a new model we suggest the last epoch for `nq`, and the highest validation accuracy with ties broken by loss for domain adaptation.

## 6. Notes for other Sieve backbones

| Recipe (train) | Median tokens | p95 | Max | Over 512 |
|---|---|---|---|---|
| `nq`, `nq_legacy` | 203 | 244 (`nq`) | 294 | 0% |
| `medqa` | 1231 | 1886 | 2504 | 100% |
| `astroqa` | 1107 | 1517 | 1904 | 99% |

Longformer tokens. Truncation can remove the conflict passage and make the label wrong.

**Class order.** The paper code derived the class order from an unordered `set`. `nq_legacy` has `answerable` at index 1 and its child `astroqa` at index 0, so the inherited head starts with swapped classes. The effect on the final model was not measured. `train_sieve.py --init reference` reproduces the released order. With any other Sieve as parent, its own order is kept.

**Table 11.** The Longformer row uses `nq`; the DeBERTa and RoBERTa rows use `nq_legacy`. Train new backbones with `nq` for a like-for-like comparison. The RoBERTa values appear to be exchanged between NQ-google and RealtimeQA when compared with the logged runs.

## 7. Sieve verification

- **Training data.** Per-class counts of all recipes match the training logs. Byte identity with the data used at training time cannot be checked.
- **Released Sieves.** On all eight test sets the examples and their order match the logged paper runs, and so does every decision. The largest difference in predicted probability is 3e-5.

| Test set | Macro-F1 | TPR | TNR |
|---|---|---|---|
| NQ-google | 0.933 | 0.889 | 0.990 |
| NQ-wiki | 0.753 | 0.591 | 0.984 |
| WebQ | 0.743 | 0.578 | 0.992 |
| RealtimeQA | 0.912 | 0.816 | 1.000 |
| RAG-Bench | 0.444 | 0.208 | 0.984 |
| MedQA | 0.965 | 0.926 | 0.996 |
| BioASQ | 0.850 | 0.768 | 0.932 |
| AstroQA | 0.947 | 0.933 | 0.962 |

- **Table 10** (`sieve_thresholds` in `AstroQA.json`). Macro-F1 / TPR / TNR on AstroQA:

| Threshold | Reproduced | Paper |
|---|---|---|
| 0.00 | 0.265 / 1.000 / 0.000 | 0.264 / 1.000 / 0.000 |
| 0.10 | 0.923 / 0.962 / 0.908 | 0.923 / 0.961 / 0.908 |
| 0.30 | 0.933 / 0.933 / 0.941 | 0.933 / 0.937 / 0.940 |
| 0.50 | 0.947 / 0.933 / 0.962 | 0.947 / 0.937 / 0.962 |
| 0.70 | 0.940 / 0.913 / 0.962 | 0.939 / 0.915 / 0.962 |
| 0.90 | 0.946 / 0.894 / 0.984 | 0.946 / 0.892 / 0.983 |
| 1.00 | 0.390 / 0.000 / 1.000 | 0.390 / 0.000 / 1.000 |

- **Retraining `nq` on an RTX 4090.** Sieve macro-F1 of the last epoch:

| Test set | Released | Unseeded head, run 1 | Unseeded head, run 2 | Seeded (seed 42, two identical runs) |
|---|---|---|---|---|
| NQ-google | 0.933 | 0.933 | 0.915 | 0.911 |
| NQ-wiki | 0.753 | 0.852 | 0.920 | 0.896 |

The paper code created the classification head before seeding, so every run started from a different head. With `set_seed` before model creation, two runs gave identical weights (SHA-256), validation losses and predictions. On 2026-12-07 the release code reproduced the same weights on an RTX 4090, and on an RTX PRO 6000 it gave identical weights in the paper's environment and in a fresh install. Weights differ between the two GPU models from the first training step (presumably dropout masks), so the column above is GPU-specific. Seeded determinism was not tested for the Sage.

## 8. Differences from the paper text

| Item | Paper | Records |
|---|---|---|
| Sieve learning rate | 2e-4 | 2e-5 |
| Sieve epochs | up to 15, early stopping | 10 (NQ), 15 (MedQA), 9 (AstroQA); no early stopping |
| Sieve precision | BF16 | FP32 |
| Domain adaptation | fewer than 200 samples per domain | MedQA 196 per class; AstroQA 460 + 216 |
| Sage learning rate and epochs | 2e-5, 3 epochs | 2e-4; see section 9 |
| Repeated runs | averaged over at least two seeds | Table 15 values equal one logged run per row |
| BioASQ row of Table 15 | not stated | uses the MedQA Sieve |

The checkpoints behind Table 5 and Figure 6 could not be identified.

## 9. Sage recipes

LoRA adapters trained with TRL `SFTTrainer`: r 8, alpha 16, dropout 0.1, targets `q_proj` and `v_proj`, `paged_adamw_32bit`, learning rate 2e-4 with linear decay, warmup 0.05, batch 2 × 8, gradient checkpointing, seed 42.

| | `nq_llama` | `nq_med42` | `nq_astrosage` |
|---|---|---|---|
| Trained | 2025-03-06 | 2025-07-31 | 2025-10-03 |
| Schedule | 6 epochs, 3,300 steps | 3 epochs, 825 steps | 31 epochs, 1,550 steps |
| Checkpoint used | step 660 | step 495 | step 1,550 |
| Maximum length | 4096 (`max_seq_length`) | 4096 (`max_seq_length`) | 1024 (`max_length`) |
| Trainer BF16 flag | off (BF16 weights) | off (BF16 weights) | on |
| Attention in the committed code | flash_attention_2 | flash_attention_2 | flash_attention_2 |

The training text is the base model's chat template over system instruction, documents with question, and answer (`answers[0]` or `unanswerable`). AstroSage uses the Llama-3.1 template. The loss covers the whole text. Because the pad token is set to the EOS token, EOS positions are excluded from the loss; for Llama-3 and Med42 this is the end-of-turn token, which may explain why these Sages continue after the answer.

Verified: train and validation sizes, and the *first* training example, match the logs for all three. Other examples were not logged.

Known limits:

- The `nq_llama` Hub repository contains two runs. The paper uses step 660 of the second.
- `nq_retrieved` was uploaded in May 2025, after `nq_llama` was trained. The original file is not on the Hub; the match above suggests the content is the same.
- This code uses SDPA attention and a newer TRL than the paper runs.

## 10. System evaluation

1. The Sieve scores the test set. `P(answerable) >= 0.5` passes the example to the Sage; otherwise the output is `conflict`.
2. The Sage generates for **all** examples in test-set order, as in the paper runs, because batch padding affects greedy outputs. The flagged outputs are then overwritten. This code therefore does not measure the latency of an early-exit system.
3. Generation is greedy: at most 10 new tokens, BF16, left padding, batch 8, prompts truncated to 2,048 tokens. The BOS token appears twice, as in the paper runs.
4. An output containing `unanswerable` or `I don't know` is unanswerable, one containing `conflict` is conflict, and anything else is answerable.

**System Acc.** is the share of final outputs containing the label (an answer, `unanswerable`, or `conflict`) under token matching. **Macro-F1** averages the F1 of the three states. The general-domain system prompt also mentions `conflict`; the expert-domain prompt and the training prompt do not.

## 11. System verification

Released checkpoints re-run with an earlier version of this evaluation code, compared with the per-example outputs logged by the paper runs. On 2026-12-07 the release code was re-run on an RTX PRO 6000 in an environment installed from `requirements.txt`: all 11,248 Sieve probabilities, Sage outputs and final outputs were identical to the earlier PRO 6000 run, and every Table 15 column except latency matched the paper. "Same outputs" is the share of examples whose final output string is identical.

| Test set | n | Paper: System Acc. / Macro-F1 | RTX PRO 6000 | Same outputs | RTX 4090 | Same outputs |
|---|---|---|---|---|---|---|
| NQ-google | 226 | 0.796 / 0.731 | 0.796 / 0.731 | 100% | 0.779 / 0.712 | 95.1% |
| NQ-wiki | 3,297 | 0.638 / 0.632 | 0.638 / 0.632 | 100% | 0.638 / 0.633 | 93.0% |
| WebQ | 2,096 | 0.578 / 0.562 | 0.578 / 0.562 | 100% | 0.579 / 0.563 | 92.7% |
| RealtimeQA | 187 | 0.802 / 0.734 | 0.802 / 0.734 | 100% | 0.802 / 0.734 | 92.5% |
| RAG-Bench | 4,052 | 0.368 / 0.375 | 0.368 / 0.375 | 100% | 0.370 / 0.375 | 90.9% |
| MedQA | 491 | 0.682 / 0.766 | 0.682 / 0.766 | 100% | 0.672 / 0.757 | 96.3% |
| BioASQ | 610 | 0.428 / 0.552 | 0.428 / 0.552 | 100% | 0.431 / 0.554 | 92.6% |
| AstroQA | 289 | 0.630 / 0.662 | 0.630 / 0.662 | 100% | 0.626 / 0.664 | 98.6% |

From the RTX PRO 6000 outputs, every other column of Table 15 (coverage, selective accuracy, per-state F1 and the four outcome counts) also matches the paper. On the paper's GPU model (RTX PRO 6000 Blackwell), all 11,248 final outputs are identical to the logged ones. On an RTX 4090 with the same environment 91–99% are identical, 98–99.5% of predicted states agree, and metrics differ by at most 0.02. We attribute this to BF16 numerics differing between GPUs.

Retraining `nq_astrosage` once (RTX 4090, 55 minutes, before seeding was added):

| | Paper run | Retrained |
|---|---|---|
| Final train loss | 0.564 | 0.560 |
| Final validation loss | 0.722 | 0.705 |
| AstroQA System Acc. | 0.630 | 0.633 |
| AstroQA Macro-F1 | 0.662 | 0.607 |
