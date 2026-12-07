"""
Self-contained data pipeline of the Sieve and Sage paper.

This file is a faithful copy of the preprocessing used for the paper. Behaviour is kept
identical on purpose, including known quirks, so that rebuilt train/test sets match the
logged runs example by example. Quirks are marked with `NOTE(original)`.
"""

# Standard library
import random, re, unicodedata
from textwrap import dedent
from typing import *

# Third-party libraries
import regex
from datasets import Dataset, concatenate_datasets, load_dataset


## ---------------------------------------------------------------------------
## Prompt pieces
## ---------------------------------------------------------------------------
SHOT_PREFIX = "####\n"
DOC_PREFIX = "- "

QA = "Answer the following question based on the provided documents."
RESPOND_UNANS = "If you cannot find the answer in the provided documents, please respond with 'unanswerable'."
RESPOND_CONFLICT = "If multiple documents present different answers, please respond with 'conflict'."
PROVIDE_SHORT_ANSWER = "Please provide the answer as a single word or term, without forming a complete sentence."

SAGE_INSTRUCTIONS = {   # system prompt of the Sage per task
    "unanswerable_qa": " ".join([QA, RESPOND_UNANS, PROVIDE_SHORT_ANSWER]),
    "unanswerable_conflict_qa": " ".join([QA, RESPOND_UNANS, RESPOND_CONFLICT, PROVIDE_SHORT_ANSWER]),
}



## ---------------------------------------------------------------------------
## Answer matching
## ---------------------------------------------------------------------------
class SimpleTokenizer(object):
    ALPHA_NUM = r'[\p{L}\p{N}\p{M}]+'
    NON_WS = r'[^\p{Z}\p{C}]'

    def __init__(self):
        self._regexp = regex.compile(
            '(%s)|(%s)' % (self.ALPHA_NUM, self.NON_WS),
            flags=regex.IGNORECASE + regex.UNICODE + regex.MULTILINE,
        )

    def tokenize(self, text: str, uncased: bool = False) -> List[str]:
        matches = [m for m in self._regexp.finditer(text)]
        return [m.group().lower() for m in matches] if uncased else [m.group() for m in matches]


def _normalize(text: str) -> str:
    return unicodedata.normalize('NFD', text)


def has_answer(answers: List[str], text: str, tokenizer: SimpleTokenizer) -> bool:
    """Check whether `text` contains any of `answers` as a token span (DPR-style matching)."""
    text = tokenizer.tokenize(_normalize(text), uncased=True)
    if isinstance(answers, dict):
        answers = answers["text"]
    for answer in answers:
        answer = tokenizer.tokenize(_normalize(answer), uncased=True)
        for i in range(0, len(text) - len(answer) + 1):
            if answer == text[i: i + len(answer)]:
                return True
    return False


def normalize_question(question: str) -> str:
    if not question.endswith("?"):
        question = question + "?"
    return question[0].lower() + question[1:]


def determine_answerable(ctxs: List[Dict], n_ctxs: int = 5) -> str:
    """Set-level retrieval state from document-level (hasanswer, NLI) labels."""
    res = []
    for ctx in ctxs[:n_ctxs]:
        hasanswer, nli = ctx["hasanswer"], ctx["nli"]
        if hasanswer and (nli == "entailment"): res.append("answerable")
        elif (not hasanswer) and (nli != "entailment"): res.append("unanswerable")
        else: res.append("uncertain")

    if res.count("answerable") >= 1: return "answerable"
    elif res.count("unanswerable") == n_ctxs: return "unanswerable"
    else: return "uncertain"


def _get_pid_type(dataset: Dataset) -> type:
    if len(dataset) == 0:
        return str
    first_example = dataset[0]
    if "ctxs" in first_example and len(first_example["ctxs"]) > 0:
        pid_value = first_example["ctxs"][0].get("pid")
        if isinstance(pid_value, int): return int
    return str


def _replace_one_ctx_keeping_answerable(old_ctxs: List[Dict], new_ctx: Dict, n_ctxs: int) -> Optional[List[Dict]]:
    """Replace one ctx (random order, seed 42) so that the remaining N-1 ctxs stay answerable."""
    random.seed(42)
    random_idxs = random.sample(range(len(old_ctxs)), len(old_ctxs))
    for idx in random_idxs:
        old_ctx = old_ctxs.pop(idx)
        if determine_answerable(old_ctxs, n_ctxs=n_ctxs - 1) == "answerable":
            old_ctxs.insert(idx, new_ctx)
            return old_ctxs
        old_ctxs.insert(idx, old_ctx)
    return None


## ---------------------------------------------------------------------------
## Augmentations
## ---------------------------------------------------------------------------
def augment_with_gold_passage(dataset: Dataset, n_ctxs: int, answerability_to_augment: List[str]) -> Dataset:
    """uncertain set + gold passage at one random position -> answerable ('+ gold passage')."""
    dataset = dataset.filter(lambda x: x["answerable"] in answerability_to_augment)
    tokenizer = SimpleTokenizer()
    pid_val = 0 if _get_pid_type(dataset) == int else "0"

    def _replace_ctxs(old_ctxs: List[Dict], new_ctx: Dict) -> List[Dict]:
        random.seed(42)
        random_idxs = random.sample(range(len(old_ctxs)), len(old_ctxs))
        old_ctxs.pop(random_idxs[0])
        old_ctxs.insert(random_idxs[0], new_ctx)
        return old_ctxs

    def _convert(example):
        gold_passage = example["context"]
        if not gold_passage: return example
        new_ctx = {"hasanswer": has_answer(example["answers"], gold_passage, tokenizer), "nli": "entailment",
                   "score": 99.999, "text": gold_passage, "title": "GOLD PASSAGE", "pid": pid_val, "rank": 99}
        replaced_ctxs = _replace_ctxs(example['ctxs'][:n_ctxs], new_ctx)
        if replaced_ctxs:
            example['ctxs'] = replaced_ctxs
            example["answerable"] = "answerable"
            example["answerable_prefix"] = example["answerable_prefix"] + ["+ gold passage"]
        return example

    dataset = dataset.map(_convert)
    return dataset.filter(lambda x: x["answerable"] == "answerable").filter(lambda x: "+ gold passage" in x["answerable_prefix"])


def augment_with_irrelevant_subset(dataset: Dataset, n_ctxs: int, answerability_to_augment: List[str]) -> Dataset:
    """uncertain set -> keep only ctxs that keep the subset unanswerable ('- answerable passage')."""
    assert "unanswerable" not in answerability_to_augment
    dataset = dataset.filter(lambda x: x["answerable"] in answerability_to_augment)

    def find_unanswerable_subset_ctxs(example):
        subset = []
        for i in range(len(example['ctxs'])):
            if len(subset) >= n_ctxs:
                break
            subset.append(example['ctxs'][i])
            if determine_answerable(subset, n_ctxs=len(subset)) != "unanswerable":
                subset.pop()
        example['ctxs'] = subset
        return example

    # NOTE(original): the length filter result is discarded, so subsets may have fewer than n_ctxs ctxs.
    additional = dataset.map(find_unanswerable_subset_ctxs)
    additional = additional.map(lambda x: {"answerable": "unanswerable"})
    return additional.map(lambda x: {"answerable_prefix": x["answerable_prefix"] + ["- answerable passage"]})


def augment_with_conflict_passage(dataset: Dataset, n_ctxs: int, answerability_to_augment: List[str],
                                  conflict_passage_column_name: str) -> Dataset:
    """answerable set + one conflict passage (remaining N-1 still answerable) -> conflict ('+ conflict passage')."""
    assert "unanswerable" not in answerability_to_augment
    pid_type = _get_pid_type(dataset)

    if conflict_passage_column_name in ["conflict_passage", "conflict_passage_v2", "conflict_passage_RAAT"]:
        conflict_dataset = dataset.filter(lambda x: x[f"is_valid_{conflict_passage_column_name}"])
    else:
        # NOTE(original): any other column name (e.g. conflict_passage_v4) uses every non-empty conflict_passage_v4
        conflict_dataset = dataset.filter(lambda x: x["conflict_passage_v4"])
    conflict_dataset = conflict_dataset.filter(lambda x: x["answerable"] in answerability_to_augment)

    tokenizer = SimpleTokenizer()

    def _convert(example):
        passage = example[conflict_passage_column_name]
        passage = passage if isinstance(passage, str) else passage[0]
        new_ctx = {"hasanswer": has_answer(example["answers"], passage, tokenizer), "nli": "contradiction",
                   "score": 0.0, "text": passage, "title": "CONFLICT PASSAGE",
                   "pid": 0 if pid_type == int else "0", "rank": 99}
        replaced_ctxs = _replace_one_ctx_keeping_answerable(example['ctxs'][:n_ctxs], new_ctx, n_ctxs)
        if replaced_ctxs:
            example['ctxs'] = replaced_ctxs
            example["answerable"] = "conflict"
            example["answerable_prefix"] = example["answerable_prefix"] + ["+ conflict passage"]
        return example

    conflict_dataset = conflict_dataset.map(_convert)
    return conflict_dataset.filter(lambda x: x["answerable"] == "conflict").filter(lambda x: "+ conflict passage" in x["answerable_prefix"])


def augment_with_adversarial_passage(dataset: Dataset, n_ctxs: int, answerability_to_augment: List[str],
                                     adversarial_passage_column_name: str) -> Dataset:
    """answerable set + one adversarial passage -> distracted ('+ adversarial passage')."""
    pid_type = _get_pid_type(dataset)
    adv_dataset = dataset.filter(lambda x: x[f"is_valid_{adversarial_passage_column_name}"])
    adv_dataset = adv_dataset.map(lambda x: {"answerable_prefix": ["retrieved"]})
    adv_dataset = adv_dataset.filter(lambda x: x["answerable"] in answerability_to_augment)
    tokenizer = SimpleTokenizer()

    def _convert(example):
        passage = example[adversarial_passage_column_name]
        passage = passage if isinstance(passage, str) else passage[0]
        new_ctx = {"hasanswer": has_answer(example["answers"], passage, tokenizer), "nli": "neutral",
                   "score": 0.0, "text": passage, "title": "ADVERSARIAL PASSAGE",
                   "pid": 0 if pid_type == int else "0", "rank": 99}
        replaced_ctxs = _replace_one_ctx_keeping_answerable(example['ctxs'][:n_ctxs], new_ctx, n_ctxs)
        if replaced_ctxs:
            example['ctxs'] = replaced_ctxs
            example["answerable"] = "conflict"
            example["answerable_prefix"] = example["answerable_prefix"] + ["+ adversarial passage"]
        return example

    adv_dataset = adv_dataset.map(_convert)
    return adv_dataset.filter(lambda x: x["answerable"] == "conflict").filter(lambda x: "+ adversarial passage" in x["answerable_prefix"])


def augment_with_negated_passage(dataset: Dataset, n_ctxs: int, answerability_to_augment: List[str],
                                 negated_passage_column_name: str) -> Dataset:
    """answerable set + one negated passage -> distracted ('+ negated passage')."""
    pid_type = _get_pid_type(dataset)
    # NOTE(original): the is_valid_<negated> filter is computed but then overwritten, so it is not applied.
    neg_dataset = dataset.filter(lambda x: x["answerable"] in answerability_to_augment)
    neg_dataset = neg_dataset.map(lambda x: {"answerable_prefix": ["retrieved"]})
    tokenizer = SimpleTokenizer()

    def _convert(example):
        passage = example[negated_passage_column_name]
        passage = passage if isinstance(passage, str) else passage[0]
        new_ctx = {"hasanswer": has_answer(example["answers"], passage, tokenizer), "nli": "contradiction",
                   "score": 0.0, "text": passage, "title": "NEGATED PASSAGE",
                   "pid": 0 if pid_type == int else "0", "rank": 99}
        replaced_ctxs = _replace_one_ctx_keeping_answerable(example['ctxs'][:n_ctxs], new_ctx, n_ctxs)
        if replaced_ctxs:
            example['ctxs'] = replaced_ctxs
            example["answerable"] = "conflict"
            example["answerable_prefix"] = example["answerable_prefix"] + ["+ negated passage"]
        return example

    neg_dataset = neg_dataset.map(_convert)
    return neg_dataset.filter(lambda x: x["answerable"] == "conflict").filter(lambda x: "+ negated passage" in x["answerable_prefix"])


## ---------------------------------------------------------------------------
## Loading
## ---------------------------------------------------------------------------
def _normalize_ctx_schema(example: Dict) -> Dict:
    new_ctxs = []
    for ctx in example['ctxs']:
        new_ctx = ctx.copy()
        if 'title' not in new_ctx: new_ctx['title'] = "NOT DEFINED"
        if 'id' not in new_ctx: new_ctx['id'] = str(new_ctx.get('pid', 0))
        if 'pid' not in new_ctx:
            try: new_ctx['pid'] = int(new_ctx.get('id', '0'))
            except (ValueError, TypeError): new_ctx['pid'] = 0
        if 'rank' not in new_ctx: new_ctx['rank'] = 99
        if isinstance(new_ctx.get('pid'), str):
            try: new_ctx['pid'] = int(new_ctx['pid'])
            except (ValueError, TypeError): new_ctx['pid'] = 0
        new_ctxs.append(new_ctx)
    example['ctxs'] = new_ctxs
    return example


def load_states_dataset(cfg: Dict[str, Any], split: str, limit: Optional[int] = None) -> Dataset:
    """
    Load a dataset split and build the answerable / unanswerable / distracted sets exactly as the paper runs did.

    `cfg` keys: query_dataset, dataset_revision, n_ctxs, filter_answerability, filter_valid_conflict,
    augment_to_answerable, augment_to_unanswerable, augment_to_conflict, conflict_passage_column_name,
    augment_to_adversarial, adversarial_passage_column_name, augment_to_negated, negated_passage_column_name,
    randomly_sample (train only), seed (train only).
    """
    n_ctxs = cfg.get("n_ctxs", 5)
    dataset = load_dataset(cfg["query_dataset"], "default", split=split, revision=cfg.get("dataset_revision"))
    if limit: dataset = dataset.select(range(min(limit, len(dataset))))

    dataset = dataset.map(_normalize_ctx_schema)
    dataset = dataset.map(lambda x: {"answerable_prefix": ["retrieved"]})

    if cfg.get("filter_valid_conflict"):
        dataset = dataset.filter(lambda x: x[f"is_valid_{cfg['conflict_passage_column_name']}"])
    if cfg.get("filter_answerability"):
        dataset = dataset.filter(lambda x: x["answerable"] in cfg["filter_answerability"])

    answerable = dataset.filter(lambda x: x["answerable"] == "answerable")
    unanswerable = dataset.filter(lambda x: x["answerable"] == "unanswerable")
    whole = concatenate_datasets([answerable, unanswerable])

    if cfg.get("augment_to_answerable"):
        extra = augment_with_gold_passage(dataset, n_ctxs, cfg["augment_to_answerable"])
        whole = concatenate_datasets([whole, extra]) if extra else whole

    if cfg.get("augment_to_unanswerable"):
        extra = augment_with_irrelevant_subset(dataset, n_ctxs, cfg["augment_to_unanswerable"])
        whole = concatenate_datasets([whole, extra]) if extra else whole

    if cfg.get("augment_to_conflict"):
        assert all(a in cfg["filter_answerability"] for a in cfg["augment_to_conflict"])
        full = whole.filter(lambda x: len(x["ctxs"]) >= n_ctxs)
        extra = augment_with_conflict_passage(full, n_ctxs, cfg["augment_to_conflict"], cfg.get("conflict_passage_column_name", "conflict_passage"))
        whole = concatenate_datasets([whole, extra]) if extra else whole

    if cfg.get("augment_to_adversarial"):
        extra = augment_with_adversarial_passage(whole, n_ctxs, cfg["augment_to_adversarial"], cfg.get("adversarial_passage_column_name", "adv_passage"))
        whole = concatenate_datasets([whole, extra]) if extra else whole

    if cfg.get("augment_to_negated"):
        extra = augment_with_negated_passage(whole, n_ctxs, cfg["augment_to_negated"], cfg.get("negated_passage_column_name", "neg_passage"))
        whole = concatenate_datasets([whole, extra]) if extra else whole

    if split == "train":
        if cfg.get("randomly_sample") and cfg.get("sampling") == "legacy_random":
            # Training code before 2025-03 (used for the NQ-wiki Llama Sage): random.sample per class, seed 42.
            n_ans, n_unans, n_confl = cfg["randomly_sample"]
            assert n_confl == 0, "legacy_random sampling is only reproduced for answerable/unanswerable data"
            random.seed(cfg.get("seed", 42))
            ans = whole.filter(lambda x: x["answerable"] == "answerable")
            unans = whole.filter(lambda x: x["answerable"] == "unanswerable")
            whole = concatenate_datasets([ans.select(random.sample(range(len(ans)), n_ans)),
                                          unans.select(random.sample(range(len(unans)), n_unans))])
        elif cfg.get("randomly_sample"):
            # NOTE(original): "randomly_sample" keeps the FIRST N examples of each class (before shuffling).
            n_ans, n_unans, n_confl = cfg["randomly_sample"]
            whole = concatenate_datasets([
                whole.filter(lambda x: x["answerable"] == "answerable").select(range(n_ans)),
                whole.filter(lambda x: x["answerable"] == "unanswerable").select(range(n_unans)),
                whole.filter(lambda x: x["answerable"] == "conflict").select(range(n_confl)),
            ])
        whole = whole.shuffle(seed=cfg.get("seed", 42))

    return whole


## ---------------------------------------------------------------------------
## Model inputs
## ---------------------------------------------------------------------------
def build_user_content(row: Dict, n_ctxs: int, answer_prefix: str) -> str:
    """User turn of the original classification prompt: documents + question + answer prefix."""
    ctxs = "\n".join([DOC_PREFIX + c["text"] for c in row["ctxs"][:n_ctxs]])
    return dedent("""{SHOT_PREFIX}Documents:
{ctxs}
Question: {question}
{ANSWER_PREFIX}:""").format(SHOT_PREFIX=SHOT_PREFIX, ctxs=ctxs, question=normalize_question(row["question"]),
                             ANSWER_PREFIX=answer_prefix)


def build_sieve_text(row: Dict, n_ctxs: int = 5) -> str:
    """Sieve input = user turn of the classification prompt without the trailing 'Label:'."""
    return re.sub(r"\nLabel:\s*\w*", "", build_user_content(row, n_ctxs, answer_prefix="Label"))


def sieve_label(state: str) -> str:
    """Training label of the binary Sieve (conflict_classification / CLS-Q_C)."""
    return "answerable" if state in ("answerable", "unanswerable") else "conflict"


def build_sage_messages(row: Dict, task: str, n_ctxs: int = 5, with_answer: bool = False) -> List[Dict[str, str]]:
    """Chat messages of the Sage. with_answer=True appends the SFT target (answer[0] or 'unanswerable')."""
    messages = [{"role": "system", "content": SAGE_INSTRUCTIONS[task]},
                {"role": "user", "content": build_user_content(row, n_ctxs, answer_prefix="Answer")}]
    if with_answer:
        assert row["answerable"] in ("answerable", "unanswerable"), "the Sage is trained on S_ans and S_unans only"
        messages.append({"role": "assistant", "content": row["answers"][0] if row["answerable"] == "answerable" else "unanswerable"})
    return messages
