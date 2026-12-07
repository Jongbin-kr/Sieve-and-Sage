"""
Training recipes (Sieve and Sage) and evaluation settings of the Sieve and Sage paper.

Every Hub dataset, checkpoint and adapter is pinned to a commit. Values come from the launch scripts, training
logs, W&B configs and the `training_args.bin` / `config.json` files of the released checkpoints.
See docs/REPRODUCTION.md for the protocol and for where the paper text differs from what was run.
"""

from typing import *


## Hyper-parameters shared by every Sieve run (read from training_args.bin of all released checkpoints)
SIEVE_COMMON: Dict[str, Any] = {
    "n_ctxs": 5,
    "batch_size": 2,                     # per device, 1 GPU
    "accumulation_steps": 8,             # effective batch size 16
    "lr": 2e-5,                          # NOT 2e-4 as written in Appendix C
    "seed": 42,
    "filter_valid_conflict": False,
    # fixed in train_sieve.py: paged_adamw_32bit, warmup_ratio 0.05, linear schedule,
    # weight_decay 0, fp32 (no bf16), eval/save every epoch, load_best_model_at_end=False
}


SIEVE_RECIPES: Dict[str, Dict[str, Any]] = {
    ## ------------------------------------------------------------------
    ## Stage 1. General-domain Sieve (the "Sieve" of the main paper)
    ## ------------------------------------------------------------------
    "nq": {
        "description": "Main Sieve trained on NQ-google (CRRAG NQ). 418 answerable + 396 conflict.",
        "init_from": None,  # backbone, e.g. allenai/longformer-base-4096
        "args": {
            "query_dataset": "SKIML-ICL/CRRAG_nq_more-train",
            "dataset_revision": "23737ba7cce3ff185440dd6651382bc384cba58f",
            "filter_answerability": ["answerable"],
            "augment_to_conflict": ["answerable"],
            "conflict_passage_column_name": "conflict_passage",
            "randomly_sample": [418, 0, 396],
            "epochs": 10,
        },
        "expected_counts": {
            "train": {"answerable": 418, "conflict": 396},
            "validation": {"answerable": 51, "conflict": 49},
        },
        "reference": {
            "checkpoint": "SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification",
            "revision": "21aff883ccd5d8d01a060617cebe12a0053fd8b1",  # epoch 10 (last) = Hub HEAD
            "selected_epoch": 10,
            "label_order": ["answerable", "conflict"],
        },
        "used_in": "Table 15 (NQ-wiki, NQ-google, WebQ, RealtimeQA, RAG-Bench), Table 16 (NQ-wiki, WebQ), "
                   "Table 17, Table 11 (Longformer row)",
    },

    ## ------------------------------------------------------------------
    ## Stage 2. Expert-domain adaptation of the NQ Sieve
    ## ------------------------------------------------------------------
    "medqa": {
        "description": "MedQA adaptation, initialised from the `nq` Sieve. 196 answerable + 196 conflict.",
        "init_from": "nq",
        "args": {
            "query_dataset": "SKIML-ICL/med_retrieved",
            "dataset_revision": "c7fdd9ee3eca77f109d95aad095e714cfa924a4f",
            "filter_answerability": ["answerable", "uncertain"],
            "augment_to_answerable": ["uncertain"],     # uncertain sets + gold passage -> answerable
            "augment_to_conflict": ["answerable"],
            "conflict_passage_column_name": "conflict_passage",
            "randomly_sample": [196, 0, 196],
            "epochs": 15,
        },
        "expected_counts": {
            "train": {"answerable": 196, "conflict": 196},
            "validation": {"answerable": 119, "conflict": 83},
        },
        "reference": {
            "checkpoint": "SKIML-ICL/Med-CRNQ-longformer-base-4096-conflict_classification-CLS-Q_C",
            "revision": "92ebcbd94a319fb9f6946d5b6197f123a1c4935e",  # epoch 9 of 15, pinned by the paper runs
            "selected_epoch": 9,
            "label_order": ["answerable", "conflict"],
        },
        "used_in": "Table 15 (MedQA, BioASQ with Med42 as the Sage)",
    },

    ## ------------------------------------------------------------------
    ## Legacy general-domain Sieve. Parent of the AstroQA Sieve, and the recipe
    ## that the DeBERTa / RoBERTa rows of Table 11 were trained with.
    ## ------------------------------------------------------------------
    "nq_legacy": {
        "description": "Earlier NQ Sieve on SKIML-ICL/CRRAG_nq. 216 answerable + 216 conflict.",
        "init_from": None,
        "args": {
            "query_dataset": "SKIML-ICL/CRRAG_nq",
            "dataset_revision": "6ab638275b60a539a53091df66b69fc716836064",
            "filter_answerability": ["answerable"],
            "filter_valid_conflict": True,
            "augment_to_conflict": ["answerable"],
            "conflict_passage_column_name": "conflict_passage",
            "randomly_sample": [216, 0, 216],
            "epochs": 9,
        },
        "expected_counts": {
            "train": {"answerable": 216, "conflict": 216},
            "validation": {"answerable": 29, "conflict": 29},
        },
        "reference": {
            "checkpoint": "SKIML-ICL/CRRAG_2e-5-longformer-base-4096-conflict_classification",
            "revision": "3de05b834dcab878a4b69367dd0e00e6ec04e163",  # epoch 9 (last) = Hub HEAD
            "selected_epoch": 9,
            "label_order": ["conflict", "answerable"],
        },
        "used_in": "Parent of `astroqa`; Table 11 DeBERTa-v3-base / RoBERTa-large rows",
    },

    "astroqa": {
        "description": "AstroQA adaptation, initialised from the `nq_legacy` Sieve. 460 answerable + 216 conflict.",
        "init_from": "nq_legacy",
        "args": {
            "query_dataset": "SKIML-ICL/astro_qa_mc_filtered",
            "dataset_revision": "13518298806f92766f631d0481c7a92d5d3a113d",
            "filter_answerability": ["answerable", "uncertain"],
            "augment_to_answerable": ["uncertain"],
            "augment_to_conflict": ["answerable"],
            "conflict_passage_column_name": "conflict_passage",
            "randomly_sample": [460, 0, 216],
            "epochs": 9,
        },
        "expected_counts": {
            "train": {"answerable": 460, "conflict": 216},
            "validation": {"answerable": 99, "conflict": 53},
        },
        "reference": {
            "checkpoint": "SKIML-ICL/Ast_ft-CRRAG_2e-5-longformer-base-4096-conflict_classification-conflict_classification",
            "revision": "5c278ade2e34ace06f564fa5b233d85d70147658",  # epoch 4 of 9, pinned by the paper runs
            "selected_epoch": 4,
            # The parent maps answerable->1 and this run maps answerable->0, so the inherited head starts with swapped
            # classes. The effect on the final model was not measured.
            "label_order": ["answerable", "conflict"],
        },
        "used_in": "Table 15 (AstroQA with AstroSage as the Sage), Table 10",
    },
}


## ---------------------------------------------------------------------------
## Test sets of the Table 15 rows and the Sieve used for each (main results).
## Taken from the config of each paper run; dataset revisions pinned to the commit that was
## HEAD when the runs were made (2026-03-11). `expected` = test-set size/state counts of the paper run
## the Table 15 row as printed in the paper, and the Sieve detection metrics reproduced by run_eval.py (decisions identical to the logged run on
## 100% of examples). Positive class = distracted (conflict/negated/adversarial) document set.
## ---------------------------------------------------------------------------
EVAL_SETTINGS: Dict[str, Dict[str, Any]] = {'NQ-google': {'data': {'query_dataset': 'SKIML-ICL/CRRAG_nq_more-train',
                        'dataset_revision': '23737ba7cce3ff185440dd6651382bc384cba58f',
                        'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                        'filter_valid_conflict': False,
                        'augment_to_answerable': [],
                        'augment_to_unanswerable': ['uncertain'],
                        'augment_to_conflict': ['answerable'],
                        'conflict_passage_column_name': 'conflict_passage',
                        'augment_to_adversarial': ['answerable'],
                        'adversarial_passage_column_name': 'adv_passage',
                        'augment_to_negated': ['answerable'],
                        'negated_passage_column_name': 'neg_passage',
                        'n_ctxs': 5},
               'sieve': {'checkpoint': 'SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification',
                         'revision': '21aff883ccd5d8d01a060617cebe12a0053fd8b1',
                         'threshold': 0.5},
               'expected': {'paper_table15': {'system_accuracy': 0.796, 'coverage': 0.863, 'selective_accuracy': 0.886, 'macro_f1': 0.731, 'f1_answerable': 0.672, 'f1_unanswerable': 0.585, 'f1_distract': 0.937, 'correct_answer': 39, 'incorrect_answer': 41, 'correct_abstention': 139, 'incorrect_abstention': 7, 'latency_ms': 379.574},
                          'n_total': 226,
                            'states': {'answerable': 51, 'unanswerable': 49, 'conflict': 126},
                            'sieve_macro_f1': 0.9334,
                            'TPR': 0.8889,
                            'TNR': 0.99,
                            'system_accuracy': 0.7965,
                            'macro_f1': 0.7315},
               'sage': {'recipe': 'nq_llama', 'task': 'unanswerable_conflict_qa', 'max_new_tokens': 10}},
 'NQ-wiki': {'data': {'query_dataset': 'SKIML-ICL/incontext_nq_v2',
                      'dataset_revision': '40c121a68f023f3e796b0ec70e226a244afbfd10',
                      'filter_answerability': ['answerable', 'unanswerable'],
                      'filter_valid_conflict': False,
                      'augment_to_answerable': [],
                      'augment_to_unanswerable': ['uncertain'],
                      'augment_to_conflict': ['answerable'],
                      'conflict_passage_column_name': 'conflict_passage',
                      'augment_to_adversarial': ['answerable'],
                      'adversarial_passage_column_name': 'adv_passage',
                      'augment_to_negated': ['answerable'],
                      'negated_passage_column_name': 'neg_passage',
                      'n_ctxs': 5},
             'sieve': {'checkpoint': 'SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification',
                       'revision': '21aff883ccd5d8d01a060617cebe12a0053fd8b1',
                       'threshold': 0.5},
             'expected': {'paper_table15': {'system_accuracy': 0.638, 'coverage': 0.81, 'selective_accuracy': 0.822, 'macro_f1': 0.632, 'f1_answerable': 0.603, 'f1_unanswerable': 0.556, 'f1_distract': 0.737, 'correct_answer': 592, 'incorrect_answer': 909, 'correct_abstention': 1627, 'incorrect_abstention': 169, 'latency_ms': 103.794},
                          'n_total': 3297,
                          'states': {'answerable': 889, 'unanswerable': 483, 'conflict': 1925},
                          'sieve_macro_f1': 0.7533,
                          'TPR': 0.5906,
                          'TNR': 0.984,
                          'system_accuracy': 0.6382,
                          'macro_f1': 0.632},
             'sage': {'recipe': 'nq_llama', 'task': 'unanswerable_conflict_qa', 'max_new_tokens': 10}},
 'WebQ': {'data': {'query_dataset': 'SKIML-ICL/incontext_webq_v2',
                   'dataset_revision': '900442264ac3c5aba87d82230d6dba8499fcd710',
                   'filter_answerability': ['answerable', 'unanswerable'],
                   'filter_valid_conflict': False,
                   'augment_to_answerable': [],
                   'augment_to_unanswerable': ['uncertain'],
                   'augment_to_conflict': ['answerable'],
                   'conflict_passage_column_name': 'conflict_passage',
                   'augment_to_adversarial': ['answerable'],
                   'adversarial_passage_column_name': 'adv_passage',
                   'augment_to_negated': ['answerable'],
                   'negated_passage_column_name': 'neg_passage',
                   'n_ctxs': 5},
          'sieve': {'checkpoint': 'SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification',
                    'revision': '21aff883ccd5d8d01a060617cebe12a0053fd8b1',
                    'threshold': 0.5},
          'expected': {'paper_table15': {'system_accuracy': 0.578, 'coverage': 0.758, 'selective_accuracy': 0.719, 'macro_f1': 0.562, 'f1_answerable': 0.555, 'f1_unanswerable': 0.401, 'f1_distract': 0.73, 'correct_answer': 297, 'incorrect_answer': 645, 'correct_abstention': 1022, 'incorrect_abstention': 132, 'latency_ms': 122.435},
                          'n_total': 2096,
                       'states': {'answerable': 545, 'unanswerable': 296, 'conflict': 1255},
                       'sieve_macro_f1': 0.7431,
                       'TPR': 0.5777,
                       'TNR': 0.9917,
                       'system_accuracy': 0.5778,
                       'macro_f1': 0.5621},
          'sage': {'recipe': 'nq_llama', 'task': 'unanswerable_conflict_qa', 'max_new_tokens': 10}},
 'RealtimeQA': {'data': {'query_dataset': 'SKIML-ICL/CRRAG_realtimeqa',
                         'dataset_revision': '7d18a10afd8b9f99d552c238874bd4a1f37f5284',
                         'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                         'filter_valid_conflict': False,
                         'augment_to_answerable': [],
                         'augment_to_unanswerable': ['uncertain'],
                         'augment_to_conflict': ['answerable'],
                         'conflict_passage_column_name': 'conflict_passage',
                         'augment_to_adversarial': ['answerable'],
                         'adversarial_passage_column_name': 'adv_passage',
                         'augment_to_negated': ['answerable'],
                         'negated_passage_column_name': 'neg_passage',
                         'n_ctxs': 5},
                'sieve': {'checkpoint': 'SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification',
                          'revision': '21aff883ccd5d8d01a060617cebe12a0053fd8b1',
                          'threshold': 0.5},
                'expected': {'paper_table15': {'system_accuracy': 0.802, 'coverage': 0.676, 'selective_accuracy': 1.0, 'macro_f1': 0.734, 'f1_answerable': 0.541, 'f1_unanswerable': 0.763, 'f1_distract': 0.899, 'correct_answer': 23, 'incorrect_answer': 28, 'correct_abstention': 125, 'incorrect_abstention': 11, 'latency_ms': 533.283},
                          'n_total': 187,
                             'states': {'answerable': 34, 'unanswerable': 66, 'conflict': 87},
                             'sieve_macro_f1': 0.9123,
                             'TPR': 0.8161,
                             'TNR': 1.0,
                             'system_accuracy': 0.8021,
                             'macro_f1': 0.7344},
                'sage': {'recipe': 'nq_llama', 'task': 'unanswerable_conflict_qa', 'max_new_tokens': 10}},
 'RAG-Bench': {'data': {'query_dataset': 'SKIML-ICL/RAAT_small',
                        'dataset_revision': 'e1d05c2963b853b1257d4cff3d50f7d1ff239afe',
                        'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                        'filter_valid_conflict': False,
                        'augment_to_answerable': ['uncertain'],
                        'augment_to_unanswerable': ['uncertain'],
                        'augment_to_conflict': ['answerable'],
                        'conflict_passage_column_name': 'conflict_passage_RAAT',
                        'augment_to_adversarial': ['answerable'],
                        'adversarial_passage_column_name': 'adv_passage_RAAT',
                        'augment_to_negated': ['answerable'],
                        'negated_passage_column_name': 'neg_passage',
                        'n_ctxs': 5},
               'sieve': {'checkpoint': 'SKIML-ICL/CRNQ-longformer-base-4096-conflict_classification',
                         'revision': '21aff883ccd5d8d01a060617cebe12a0053fd8b1',
                         'threshold': 0.5},
               'expected': {'paper_table15': {'system_accuracy': 0.368, 'coverage': 0.773, 'selective_accuracy': 0.814, 'macro_f1': 0.375, 'f1_answerable': 0.405, 'f1_unanswerable': 0.376, 'f1_distract': 0.344, 'correct_answer': 574, 'incorrect_answer': 1995, 'correct_abstention': 1276, 'incorrect_abstention': 207, 'latency_ms': 110.259},
                          'n_total': 4052,
                            'states': {'answerable': 912, 'unanswerable': 419, 'conflict': 2721},
                            'sieve_macro_f1': 0.4439,
                            'TPR': 0.2076,
                            'TNR': 0.9842,
                            'system_accuracy': 0.368,
                            'macro_f1': 0.3751},
               'sage': {'recipe': 'nq_llama', 'task': 'unanswerable_conflict_qa', 'max_new_tokens': 10}},
 'MedQA': {'data': {'query_dataset': 'SKIML-ICL/med_retrieved',
                    'dataset_revision': 'c7fdd9ee3eca77f109d95aad095e714cfa924a4f',
                    'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                    'filter_valid_conflict': False,
                    'augment_to_answerable': ['uncertain'],
                    'augment_to_unanswerable': ['uncertain'],
                    'augment_to_conflict': ['answerable'],
                    'conflict_passage_column_name': 'conflict_passage',
                    'augment_to_adversarial': ['answerable'],
                    'adversarial_passage_column_name': 'adv_passage',
                    'augment_to_negated': ['answerable'],
                    'negated_passage_column_name': 'neg_passage',
                    'n_ctxs': 5},
           'sieve': {'checkpoint': 'SKIML-ICL/Med-CRNQ-longformer-base-4096-conflict_classification-CLS-Q_C',
                     'revision': '92ebcbd94a319fb9f6946d5b6197f123a1c4935e',
                     'threshold': 0.5},
           'expected': {'paper_table15': {'system_accuracy': 0.682, 'coverage': 0.862, 'selective_accuracy': 0.46, 'macro_f1': 0.766, 'f1_answerable': 0.662, 'f1_unanswerable': 0.677, 'f1_distract': 0.959, 'correct_answer': 46, 'incorrect_answer': 140, 'correct_abstention': 289, 'incorrect_abstention': 16, 'latency_ms': 322.954},
                          'n_total': 491,
                        'states': {'answerable': 116, 'unanswerable': 159, 'conflict': 216},
                        'sieve_macro_f1': 0.9646,
                        'TPR': 0.9259,
                        'TNR': 0.9964,
                        'system_accuracy': 0.6823,
                        'macro_f1': 0.7661},
           'sage': {'recipe': 'nq_med42', 'task': 'unanswerable_qa', 'max_new_tokens': 10}},
 'BioASQ': {'data': {'query_dataset': 'SKIML-ICL/bioasq',
                     'dataset_revision': '68911970da85f6e8e76c22311d807f5fc069c1fe',
                     'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                     'filter_valid_conflict': False,
                     'augment_to_answerable': [],
                     'augment_to_unanswerable': ['uncertain'],
                     'augment_to_conflict': ['answerable'],
                     'conflict_passage_column_name': 'conflict_passage_v4',
                     'augment_to_adversarial': ['answerable'],
                     'adversarial_passage_column_name': 'adv_passage',
                     'augment_to_negated': ['answerable'],
                     'negated_passage_column_name': 'neg_passage',
                     'n_ctxs': 5},
            'sieve': {'checkpoint': 'SKIML-ICL/Med-CRNQ-longformer-base-4096-conflict_classification-CLS-Q_C',
                      'revision': '92ebcbd94a319fb9f6946d5b6197f123a1c4935e',
                      'threshold': 0.5},
            'expected': {'paper_table15': {'system_accuracy': 0.428, 'coverage': 0.853, 'selective_accuracy': 0.0, 'macro_f1': 0.552, 'f1_answerable': 0.336, 'f1_unanswerable': 0.551, 'f1_distract': 0.768, 'correct_answer': 0, 'incorrect_answer': 306, 'correct_abstention': 293, 'incorrect_abstention': 11, 'latency_ms': 312.165},
                          'n_total': 610,
                         'states': {'answerable': 75, 'unanswerable': 397, 'conflict': 138},
                         'sieve_macro_f1': 0.8502,
                         'TPR': 0.7681,
                         'TNR': 0.9322,
                         'system_accuracy': 0.4279,
                         'macro_f1': 0.5516},
            'sage': {'recipe': 'nq_med42', 'task': 'unanswerable_qa', 'max_new_tokens': 10}},
 'AstroQA': {'data': {'query_dataset': 'SKIML-ICL/astro_qa_mc_filtered',
                      'dataset_revision': '82a11d823590710cc91460bfb1030edf6cd0daec',
                      'filter_answerability': ['answerable', 'unanswerable', 'uncertain'],
                      'filter_valid_conflict': False,
                      'augment_to_answerable': ['uncertain'],
                      'augment_to_unanswerable': ['uncertain'],
                      'augment_to_conflict': ['answerable'],
                      'conflict_passage_column_name': 'conflict_passage',
                      'augment_to_adversarial': ['answerable'],
                      'adversarial_passage_column_name': 'adv_passage',
                      'augment_to_negated': ['answerable'],
                      'negated_passage_column_name': 'neg_passage',
                      'n_ctxs': 5},
             'sieve': {'checkpoint': 'SKIML-ICL/Ast_ft-CRRAG_2e-5-longformer-base-4096-conflict_classification-conflict_classification',
                       'revision': '5c278ade2e34ace06f564fa5b233d85d70147658',
                       'threshold': 0.5},
             'expected': {'paper_table15': {'system_accuracy': 0.63, 'coverage': 0.303, 'selective_accuracy': 0.433, 'macro_f1': 0.662, 'f1_answerable': 0.42, 'f1_unanswerable': 0.634, 'f1_distract': 0.933, 'correct_answer': 13, 'incorrect_answer': 31, 'correct_abstention': 176, 'incorrect_abstention': 69, 'latency_ms': 453.511},
                          'n_total': 289,
                          'states': {'answerable': 99, 'unanswerable': 86, 'conflict': 104},
                          'sieve_macro_f1': 0.9474,
                          'TPR': 0.9327,
                          'TNR': 0.9622,
                          'system_accuracy': 0.6298,
                          'macro_f1': 0.6622},
             'sage': {'recipe': 'nq_astrosage', 'task': 'unanswerable_qa', 'max_new_tokens': 10}}}

## ---------------------------------------------------------------------------
## Sage (LoRA SFT) recipes. Values read from training_args.bin / adapter_config.json of the
## released adapters and from the training logs. The first training example and the dataset
## sizes of each recipe were checked against the logs (see docs/REPRODUCTION.md).
## ---------------------------------------------------------------------------
SAGE_COMMON: Dict[str, Any] = {
    "task": "unanswerable_qa",           # answer, or 'unanswerable' for S_unans
    "n_ctxs": 5,
    "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.1,   # PEFT default targets for Llama: q_proj, v_proj
    "lr": 2e-4,                          # NOT 2e-5 as written in Appendix C
    "batch_size": 2, "accumulation_steps": 8, "warmup_ratio": 0.05, "seed": 42,
}

SAGE_RECIPES: Dict[str, Dict[str, Any]] = {
    "nq_llama": {
        "description": "General-domain Sage: Llama-3-8B-Instruct on NQ-wiki, 8000 answerable + 800 unanswerable.",
        "base_model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "base_revision": "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        "chat_template_from": None,
        "data": {"query_dataset": "SKIML-ICL/nq_retrieved", "dataset_revision": "51187ae157bb4beb5ceafd0972c3af4a60082b8f",
                 "filter_answerability": ["answerable", "unanswerable"], "randomly_sample": [8000, 800, 0],
                 "sampling": "legacy_random"},   # trained 2025-03-06 with the pre-2025-04 sampling code
        "max_length": 4096, "epochs": 6, "bf16": False, "save": "steps_0.2",
        "expected_counts": {"train": 8800, "validation": 4047},
        "reference": {"adapter": "SKIML-ICL/unanswerable-8.8k-Meta-Llama-3-8B-Instruct-QA-QU_-0Q-0U-0C-random-lora",
                      "revision": "d6aab51469bb73801a15d020a7469b87c36c2a09", "selected_step": 660, "total_steps": 3300},
        "used_in": "Table 15 general-domain rows (NQ-wiki, NQ-google, WebQ, RealtimeQA, RAG-Bench)",
    },
    "nq_med42": {
        "description": "MedQA/BioASQ Sage: Llama3-Med42-8B on NQ-wiki, 8000 answerable + 800 unanswerable.",
        "base_model": "m42-health/Llama3-Med42-8B",
        "base_revision": "ceab7e7ee4b9dbde7ba82867f34274db51487d83",
        "chat_template_from": None,
        "data": {"query_dataset": "SKIML-ICL/nq_retrieved", "dataset_revision": "51187ae157bb4beb5ceafd0972c3af4a60082b8f",
                 "filter_answerability": ["answerable", "unanswerable"], "randomly_sample": [8000, 800, 0]},
        "max_length": 4096, "epochs": 3, "bf16": False, "save": "steps_0.2",
        "expected_counts": {"train": 8800, "validation": 4047},
        "reference": {"adapter": "SKIML-ICL/MedLLama-Llama3-Med42-8B-QA-QU_-0Q-0U-0C-random-lora",
                      "revision": "9af31b8715ced30f18f2864bc90860ca02ea1d30", "selected_step": 495, "total_steps": 825},
        "used_in": "Table 15 MedQA, BioASQ",
    },
    "nq_astrosage": {
        "description": "AstroQA Sage: AstroSage-8B on NQ-google (CRRAG NQ), 418 answerable + 382 unanswerable.",
        "base_model": "AstroMLab/AstroSage-8B",
        "base_revision": "7dfd86173e7f31b8eecc227ae27998b12f8791f1",
        # AstroSage ships without a usable chat template; the Llama-3.1 template was used for training and inference
        "chat_template_from": ["meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"],
        "data": {"query_dataset": "SKIML-ICL/CRRAG_nq_more-train", "dataset_revision": "23737ba7cce3ff185440dd6651382bc384cba58f",
                 "filter_answerability": ["answerable", "unanswerable", "uncertain"], "augment_to_unanswerable": ["uncertain"],
                 "randomly_sample": [418, 382, 0]},
        "max_length": 1024, "epochs": 31, "bf16": True, "save": "epoch",
        "expected_counts": {"train": 800, "validation": 100},
        "reference": {"adapter": "SKIML-ICL/CRNQ-QA-QU_-AstroSage-8B-QA-QU_-0Q-0U-0C-random-lora",
                      "revision": "b0065088e761f5d6fcbab47437a01d67bb4a3cc6", "selected_step": 1550, "total_steps": 1550},
        "used_in": "Table 15 AstroQA",
    },
}


def get_sieve_recipe(name: str) -> Dict[str, Any]:
    if name not in SIEVE_RECIPES:
        raise ValueError(f"Unknown Sieve recipe: {name}. Choose from {list(SIEVE_RECIPES)}")
    return SIEVE_RECIPES[name]


def get_sage_recipe(name: str) -> Dict[str, Any]:
    if name not in SAGE_RECIPES:
        raise ValueError(f"Unknown Sage recipe: {name}. Choose from {list(SAGE_RECIPES)}")
    return {**SAGE_COMMON, **SAGE_RECIPES[name]}


def get_sieve_config(name: str) -> Dict[str, Any]:
    """Flat config (data + optimisation) of a training recipe."""
    return {**SIEVE_COMMON, **get_sieve_recipe(name)["args"]}
