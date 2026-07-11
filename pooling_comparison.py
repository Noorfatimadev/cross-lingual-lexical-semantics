import os
import json
import gzip
import random
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel

from evaluation import evaluate_batch


# ----------------------------
# Utilities
# ----------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path):
    data = []

    if path.endswith(".gz"):
        f = gzip.open(path, "rt", encoding="utf8")
    else:
        f = open(path, "r", encoding="utf8")

    with f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    return data


def build_split_path(data_dir, lang, split):
    return os.path.join(data_dir, f"{lang}_{split}.jsonl.gz")


# ----------------------------
# Dataset
# ----------------------------

class WiCDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]

        sent_a = ex["sentence_a"]
        sent_b = ex["sentence_b"]

        start_a, end_a = ex["word_indices_a"]
        start_b, end_b = ex["word_indices_b"]

        enc = self.tokenizer(
            sent_a,
            sent_b,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        offsets = enc.pop("offset_mapping")[0]
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.squeeze(0)

        enc_for_seq = self.tokenizer(
            sent_a,
            sent_b,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True
        )

        seq_ids = enc_for_seq.sequence_ids()

        pos_a = []
        pos_b = []

        for i, (sid, off) in enumerate(zip(seq_ids, offsets)):
            if off is None:
                continue

            s, e = int(off[0]), int(off[1])

            if sid == 0 and not (e <= start_a or s >= end_a):
                pos_a.append(i)

            if sid == 1 and not (e <= start_b or s >= end_b):
                pos_b.append(i)

        if len(pos_a) == 0:
            pos_a = [0]
        if len(pos_b) == 0:
            pos_b = [0]

        label = ex["median_label"] - 1

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_positions_a": torch.tensor(pos_a, dtype=torch.long),
            "target_positions_b": torch.tensor(pos_b, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long)
        }

        if token_type_ids is not None:
            item["token_type_ids"] = token_type_ids

        return item


def collate(batch):
    input_ids = torch.stack([x["input_ids"] for x in batch])
    attention_mask = torch.stack([x["attention_mask"] for x in batch])
    labels = torch.stack([x["label"] for x in batch])

    pos_a = [x["target_positions_a"] for x in batch]
    pos_b = [x["target_positions_b"] for x in batch]

    token_type_ids = None
    if "token_type_ids" in batch[0]:
        token_type_ids = torch.stack([x["token_type_ids"] for x in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "target_positions_a": pos_a,
        "target_positions_b": pos_b,
        "token_type_ids": token_type_ids
    }


# ----------------------------
# Model
# ----------------------------

class WiCPoolingModel(nn.Module):
    def __init__(self, model_path, pooling="bos", dropout=0.1):
        super().__init__()

        self.pooling = pooling
        local_only = model_path.startswith("/fp/")

        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=local_only
        )

        hidden = self.encoder.config.hidden_size

        if pooling == "bos":
            classifier_input_dim = hidden
        elif pooling == "target":
            classifier_input_dim = hidden * 4
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4)
        )

    def pool_target(self, hidden, positions):
        pooled = []
        for i, p in enumerate(positions):
            vec = hidden[i, p.to(hidden.device)]
            pooled.append(vec.mean(dim=0))
        return torch.stack(pooled)

    def forward(
        self,
        input_ids,
        attention_mask,
        target_positions_a,
        target_positions_b,
        token_type_ids=None
    ):
        encoder_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        if token_type_ids is not None:
            try:
                outputs = self.encoder(**encoder_inputs, token_type_ids=token_type_ids)
            except TypeError:
                outputs = self.encoder(**encoder_inputs)
        else:
            outputs = self.encoder(**encoder_inputs)

        hidden = outputs.last_hidden_state

        if self.pooling == "bos":
            x = hidden[:, 0, :]   # [CLS] / BOS token
        else:
            vec_a = self.pool_target(hidden, target_positions_a)
            vec_b = self.pool_target(hidden, target_positions_b)

            diff = torch.abs(vec_a - vec_b)
            prod = vec_a * vec_b

            x = torch.cat([vec_a, vec_b, diff, prod], dim=-1)

        logits = self.classifier(x)
        return logits


# ----------------------------
# Training / Evaluation
# ----------------------------

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        pos_a = batch["target_positions_a"]
        pos_b = batch["target_positions_b"]

        token_type_ids = batch["token_type_ids"]
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        optimizer.zero_grad()

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_positions_a=pos_a,
            target_positions_b=pos_b,
            token_type_ids=token_type_ids
        )

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    preds = []
    gold = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        pos_a = batch["target_positions_a"]
        pos_b = batch["target_positions_b"]

        token_type_ids = batch["token_type_ids"]
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_positions_a=pos_a,
            target_positions_b=pos_b,
            token_type_ids=token_type_ids
        )

        p = torch.argmax(logits, dim=1).cpu().tolist()
        preds.extend([x + 1 for x in p])
        gold.extend([x.item() + 1 for x in batch["labels"]])

    metrics = evaluate_batch(preds, gold)
    return metrics["krippendorff_alpha"], metrics["accuracy"], preds


# ----------------------------
# Plotting
# ----------------------------

def save_plots(results, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["tab:blue", "tab:orange"]

    for idx, (strategy, metrics) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        epochs = list(range(1, len(metrics["losses"]) + 1))

        ax1.plot(epochs, metrics["losses"], marker="o", color=color, label=strategy)
        ax2.plot(epochs, metrics["alphas"], marker="o", color=color, label=strategy)

    ax1.set_title("Training Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_title("Krippendorff's α per Epoch (English dev)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Krippendorff's α")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "pooling_comparison_curves.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot -> {plot_path}")


# ----------------------------
# Run one strategy
# ----------------------------

def run_strategy(strategy, model_path, train_data, eval_data, args, device):
    print("\n" + "=" * 70)
    print(f"Pooling strategy: {strategy}")
    print("=" * 70)

    set_seed(args.seed)

    local_only = model_path.startswith("/fp/")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_only
    )

    train_ds = WiCDataset(train_data, tokenizer, max_len=args.max_len)
    eval_ds = WiCDataset(eval_data, tokenizer, max_len=args.max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate
    )

    model = WiCPoolingModel(
        model_path=model_path,
        pooling=strategy,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    losses = []
    alphas = []
    accs = []

    best_alpha = -1e9
    best_preds = None

    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        alpha, acc, preds = evaluate(model, eval_loader, device)

        losses.append(round(loss, 6))
        alphas.append(round(alpha, 6))
        accs.append(round(acc, 6))

        print(
            f"Epoch {epoch + 1:>2}/{args.epochs} | "
            f"loss={loss:.4f} | alpha={alpha:.4f} | acc={acc:.4f}"
        )

        if alpha > best_alpha:
            best_alpha = alpha
            best_preds = preds

            torch.save(
                model.state_dict(),
                os.path.join(args.output_dir, f"best_model_{strategy}.pt")
            )

            with open(
                os.path.join(args.output_dir, f"best_preds_{strategy}.jsonl"),
                "w",
                encoding="utf8"
            ) as f:
                for p in preds:
                    f.write(json.dumps({"median_label": p}) + "\n")

    return {
        "losses": losses,
        "alphas": alphas,
        "accs": accs
    }


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare BOS pooling vs target-word pooling on English WiC"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="/fp/projects01/ec403/IN5550/obligatories/2"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="bert-base-cased"
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output_dir", type=str, required=True)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Model path:", args.model_path)

    train_path = build_split_path(args.data_dir, "en", "train")
    dev_path = build_split_path(args.data_dir, "en", "dev")

    train_data = read_jsonl(train_path)
    eval_data = read_jsonl(dev_path)

    print(f"Loaded {len(train_data)} English train examples")
    print(f"Loaded {len(eval_data)} English dev examples")

    results = {}

    for strategy in ["bos", "target"]:
        metrics = run_strategy(strategy, args.model_path, train_data, eval_data, args, device)
        results[strategy] = metrics

    save_plots(results, args.output_dir)

    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, "w", encoding="utf8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results -> {results_path}")

    print("\n--- Final Results (last epoch) ---")
    print(f"{'Strategy':<12} {'Loss':>8} {'Alpha':>8} {'Acc':>8}")
    print("-" * 42)
    for strategy, metrics in results.items():
        print(
            f"{strategy:<12} "
            f"{metrics['losses'][-1]:>8.4f} "
            f"{metrics['alphas'][-1]:>8.4f} "
            f"{metrics['accs'][-1]:>8.4f}"
        )


if __name__ == "__main__":
    main()