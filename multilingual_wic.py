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
    """Reads .jsonl or .jsonl.gz files."""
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
    """
    Fox dataset format:
      /fp/projects01/ec403/IN5550/obligatories/2/en_train.jsonl.gz
      /fp/projects01/ec403/IN5550/obligatories/2/en_dev.jsonl.gz
    """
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

        # sequence_ids is not available on the tensor batch object, so tokenize once more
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

        label = ex["median_label"] - 1  # 0..3 for CrossEntropyLoss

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

class WiCModel(nn.Module):

    def __init__(self, model_path, dropout=0.1):
        super().__init__()

        local_only = model_path.startswith("/fp/")
        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=local_only
        )

        hidden = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4)
        )

    def pool(self, hidden, positions):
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

        vec_a = self.pool(hidden, target_positions_a)
        vec_b = self.pool(hidden, target_positions_b)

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
            input_ids,
            attention_mask,
            pos_a,
            pos_b,
            token_type_ids
        )

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    """
    Uses the provided course evaluation function.
    Returns:
      krippendorff_alpha, accuracy, preds, gold
    """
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
            input_ids,
            attention_mask,
            pos_a,
            pos_b,
            token_type_ids
        )

        p = torch.argmax(logits, dim=1).cpu().tolist()

        preds.extend([x + 1 for x in p])  # back to 1..4
        gold.extend([x.item() + 1 for x in batch["labels"]])

    metrics = evaluate_batch(preds, gold)

    return metrics["krippendorff_alpha"], metrics["accuracy"], preds, gold


# ----------------------------
# Plotting
# ----------------------------

def save_plots(results, output_dir):
    """
    Save one figure with:
      left: training loss curves
      right: Krippendorff's alpha curves
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for idx, (model_name, metrics) in enumerate(results.items()):
        color = colors[idx % len(colors)]
        label = model_name.split("/")[-1]

        epochs = list(range(1, len(metrics["losses"]) + 1))

        ax1.plot(epochs, metrics["losses"], marker="o", color=color, label=label)
        ax2.plot(epochs, metrics["alphas"], marker="o", color=color, label=label)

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

    plot_path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot -> {plot_path}")


# ----------------------------
# Single-model training loop
# ----------------------------

def run_model(
    model_path,
    train_data,
    eval_data,
    args,
    device
):
    print("\n" + "=" * 70)
    print(f"Model: {model_path}")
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

    model = WiCModel(model_path, dropout=args.dropout).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    losses = []
    alphas = []
    accs = []

    best_alpha = -1e9
    best_preds = None

    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        alpha, acc, preds, gold = evaluate(model, eval_loader, device)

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

            model_tag = model_path.split("/")[-1].replace("-", "_")
            torch.save(
                model.state_dict(),
                os.path.join(args.output_dir, f"best_model_{model_tag}.pt")
            )

            with open(
                os.path.join(args.output_dir, f"best_preds_{model_tag}.jsonl"),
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
        description="A2: Compare bert-base-cased vs mmBERT-base on English WiC"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="/fp/projects01/ec403/IN5550/obligatories/2"
    )
    parser.add_argument(
        "--train_langs",
        nargs="+",
        default=["en"],
        help="For A2 this should stay as en"
    )
    parser.add_argument(
        "--eval_lang",
        type=str,
        default="en",
        help="For A2 this should stay as en"
    )

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "bert-base-cased",
            "/fp/projects01/ec403/hf_models/mmBERT-base"
        ],
        help="Models to compare for A2"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Train langs:", args.train_langs)
    print("Eval lang:  ", args.eval_lang)
    print("Models:     ", args.models)

    # Load data once
    train_data = []
    for lang in args.train_langs:
        path = build_split_path(args.data_dir, lang, "train")
        d = read_jsonl(path)
        print(f"Loaded {len(d)} training examples from '{lang}' -> {path}")
        train_data.extend(d)

    eval_path = build_split_path(args.data_dir, args.eval_lang, "dev")
    eval_data = read_jsonl(eval_path)
    print(f"Loaded {len(eval_data)} evaluation examples from '{args.eval_lang}' -> {eval_path}")

    # Train all models
    all_results = {}

    for model_path in args.models:
        metrics = run_model(model_path, train_data, eval_data, args, device)
        all_results[model_path] = metrics

    # Save plots
    save_plots(all_results, args.output_dir)

    # Save numeric results
    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, "w", encoding="utf8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved metrics -> {results_path}")

    # Final summary
    print("\n--- Final Results (last epoch) ---")
    print(f"{'Model':<35} {'Loss':>8} {'Alpha':>8} {'Acc':>8}")
    print("-" * 62)
    for model_path, metrics in all_results.items():
        name = model_path.split("/")[-1]
        loss = metrics["losses"][-1]
        alpha = metrics["alphas"][-1]
        acc = metrics["accs"][-1]
        print(f"{name:<35} {loss:>8.4f} {alpha:>8.4f} {acc:>8.4f}")


if __name__ == "__main__":
    main()