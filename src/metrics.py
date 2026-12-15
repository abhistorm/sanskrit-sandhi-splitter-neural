"""Evaluation metrics for sandhi splitting.

* Exact match: predicted component sequence equals gold, word for word.
* Boundary precision/recall/F1: a boundary is the surface character offset
  at which a component ends in the joined form of the components up to that
  point.  (Because sandhi merges junction characters, genuinely ambiguous
  segmentations can share boundary offsets; exact match is the stricter
  metric and the headline number.)
* Word accuracy: fraction of gold words recovered, via longest common
  subsequence between predicted and gold sequences (order-sensitive).
* Error breakdown: correct / wrong segmentation with same word count /
  wrong word count / no segmentation found.
"""

from __future__ import annotations

from data import Example
from lexicon import Lexicon
from sandhi_rules import join_all


def boundary_offsets(words: list[int], lex: Lexicon) -> set[int]:
    offsets: set[int] = set()
    for k in range(1, len(words)):
        offsets.add(len(join_all([lex.words[i] for i in words[:k]])))
    return offsets


def _lcs(a: list[int], b: list[int]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]


def evaluate(
    predictions: list[list[int] | None],
    examples: list[Example],
    lex: Lexicon,
) -> dict:
    n = len(examples)
    exact = 0
    tp = fp = fn = 0
    word_recovered = word_total = 0
    errors = {"correct": 0, "wrong_same_count": 0,
              "wrong_count": 0, "no_segmentation": 0}
    by_length: dict[int, list[int]] = {}

    for pred, ex in zip(predictions, examples):
        gold = ex.words
        bucket = by_length.setdefault(len(gold), [0, 0])
        bucket[1] += 1
        if pred is not None and pred == gold:
            exact += 1
            bucket[0] += 1
            errors["correct"] += 1
        elif pred is None:
            errors["no_segmentation"] += 1
        elif len(pred) == len(gold):
            errors["wrong_same_count"] += 1
        else:
            errors["wrong_count"] += 1

        gold_b = boundary_offsets(gold, lex)
        pred_b = boundary_offsets(pred, lex) if pred else set()
        tp += len(gold_b & pred_b)
        fp += len(pred_b - gold_b)
        fn += len(gold_b - pred_b)

        word_recovered += _lcs(pred or [], gold)
        word_total += len(gold)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "n": n,
        "exact_match": exact / n if n else 0.0,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "word_accuracy": word_recovered / word_total if word_total else 0.0,
        "errors": errors,
        "exact_by_length": {
            str(k): {"correct": v[0], "total": v[1],
                     "accuracy": v[0] / v[1] if v[1] else 0.0}
            for k, v in sorted(by_length.items())
        },
    }
