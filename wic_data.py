from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from utils import read_jsonl


class WiCDataset(Dataset):
    def __init__(self, path: str):
        self.items = read_jsonl(path)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


@dataclass
class WiCCollator:
    tokenizer: Any
    max_length: int = 256

    def __call__(self, batch: List[Dict]):
        sent_a = [x["sentence_a"] for x in batch]
        sent_b = [x["sentence_b"] for x in batch]
        span_a = [tuple(x["word_indices_a"]) for x in batch]
        span_b = [tuple(x["word_indices_b"]) for x in batch]

        encoded = self.tokenizer(
            sent_a,
            sent_b,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets = encoded.pop("offset_mapping")
        bsz, seqlen, _ = offsets.shape
        target_mask_a = torch.zeros((bsz, seqlen), dtype=torch.float32)
        target_mask_b = torch.zeros((bsz, seqlen), dtype=torch.float32)

        for i in range(bsz):
            seq_ids = encoded.sequence_ids(i)
            sa, sb = span_a[i], span_b[i]
            has_a = has_b = False

            for j in range(seqlen):
                start, end = offsets[i, j].tolist()
                if start == end:
                    continue
                sid = seq_ids[j]
                if sid == 0 and _overlap((start, end), sa):
                    target_mask_a[i, j] = 1.0
                    has_a = True
                elif sid == 1 and _overlap((start, end), sb):
                    target_mask_b[i, j] = 1.0
                    has_b = True

            if not has_a:
                for j in range(seqlen):
                    if seq_ids[j] == 0:
                        target_mask_a[i, j] = 1.0
                        break
            if not has_b:
                for j in range(seqlen):
                    if seq_ids[j] == 1:
                        target_mask_b[i, j] = 1.0
                        break

        encoded["target_mask_a"] = target_mask_a
        encoded["target_mask_b"] = target_mask_b

        if "median_label" in batch[0] and batch[0]["median_label"] != -1:
            median = torch.tensor([int(x["median_label"]) for x in batch], dtype=torch.long)
            encoded["median_label"] = median - 1
            encoded["median_float"] = median.float()

            dists = []
            for x in batch:
                labs = x.get("labels", [])
                if not labs:
                    dists.append([0.0, 0.0, 0.0, 0.0])
                else:
                    cnt = [0, 0, 0, 0]
                    for v in labs:
                        cnt[int(v) - 1] += 1
                    total = float(len(labs))
                    dists.append([c / total for c in cnt])

            encoded["target_dist"] = torch.tensor(dists, dtype=torch.float32)

        encoded["raw_batch"] = batch
        return encoded
