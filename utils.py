import json
import random
from pathlib import Path
from typing import Dict, List

import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            ex = json.loads(line)
            if "id" not in ex:
                ex["id"] = i
            rows.append(ex)
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ord_dist(a: int, b: int, n_classes: int = 4) -> float:
    return ((a - b) / (n_classes - 1)) ** 2


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _alpha_ordinal(pred: List[int], gold: List[int], n_classes: int = 4) -> float:
    if len(pred) != len(gold) or not pred:
        return float("nan")

    observed = _mean([_ord_dist(p, g, n_classes) for p, g in zip(pred, gold)])
    all_r = pred + gold
    vals = list(range(1, n_classes + 1))
    probs = {v: all_r.count(v) / float(len(all_r)) for v in vals}

    expected = 0.0
    for a in vals:
        for b in vals:
            expected += probs[a] * probs[b] * _ord_dist(a, b, n_classes)

    if expected == 0.0:
        return 1.0
    return 1.0 - (observed / expected)


def evaluate_batch(pred: List[int], gold: List[int]) -> Dict[str, float]:
    try:
        from evaluation import evaluate_batch as course_eval
        return course_eval(pred, gold)
    except Exception:
        acc = _mean([1.0 if p == g else 0.0 for p, g in zip(pred, gold)])
        alpha = _alpha_ordinal(pred, gold)
        return {"krippendorff_alpha": alpha, "accuracy": acc}
