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


def labels_to_distribution(labels, num_classes=4):
    """
    labels: list like [3,3,4,3,4]
    returns tensor-like list [0,0,0.6,0.4]
    """
    counts = np.zeros(num_classes, dtype=np.float32)
    for lab in labels:
        counts[lab - 1] += 1.0
    counts /= counts.sum()
    return counts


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

        enc = self.tokenizer(
            sent_a,
            sent_b,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.squeeze(0)

        median_label = ex["median_label"]               # 1..4
        median_label_ce = median_label - 1              # 0..3 for CE
        full_dist = labels_to_distribution(ex["labels"], num_classes=4)

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "median_label": torch.tensor(median_label, dtype=torch.float32),   # for MSE
            "median_label_ce": torch.tensor(median_label_ce, dtype=torch.long),# for CE / argmax-based losses
            "full_dist": torch.tensor(full_dist, dtype=torch.float32)
        }

        if token_type_ids is not None:
            item["token_type_ids"] = token_type_ids

        return item


def collate(batch):
    input_ids = torch.stack([x["input_ids"] for x in batch])
    attention_mask = torch.stack([x["attention_mask"] for x in batch])

    token_type_ids = None
    if "token_type_ids" in batch[0]:
        token_type_ids = torch.stack([x["token_type_ids"] for x in batch])

    median_label = torch.stack([x["median_label"] for x in batch])
    median_label_ce = torch.stack([x["median_label_ce"] for x in batch])
    full_dist = torch.stack([x["full_dist"] for x in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "median_label": median_label,
        "median_label_ce": median_label_ce,
        "full_dist": full_dist
    }


# ----------------------------
# Losses
# ----------------------------

def squared_emd_loss_from_probs(pred_probs, target_probs):
    """
    pred_probs:   [B, K]
    target_probs: [B, K]
    Computes squared EMD as mean squared difference between CDFs.
    """
    pred_cdf = torch.cumsum(pred_probs, dim=-1)
    target_cdf = torch.cumsum(target_probs, dim=-1)
    return torch.mean((pred_cdf - target_cdf) ** 2)


def median_one_hot(labels_ce, num_classes=4):
    """
    labels_ce: [B] in {0,1,2,3}
    returns one-hot [B, 4]
    """
    return torch.nn.functional.one_hot(labels_ce, num_classes=num_classes).float()


# ----------------------------
# Model
# ----------------------------

class WiCLossComparisonModel(nn.Module):
    """
    Uses BOS/[CLS] pooling for all losses.
    For fairness, only the loss function changes.
    """
    def __init__(self, model_path, loss_name, dropout=0.1):
        super().__init__()

        self.loss_name = loss_name
        local_only = model_path.startswith("/fp/")

        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=local_only
        )

        hidden = self.encoder.config.hidden_size

        if loss_name == "mse":
            output_dim = 1
        else:
            output_dim = 4

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, output_dim)
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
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
        bos = hidden[:, 0, :]   # BOS / [CLS]
        out = self.head(bos)
        return out


# ----------------------------
# Training / Evaluation
# ----------------------------

def compute_loss(loss_name, outputs, batch, device):
    """
    outputs:
      - mse: [B,1]
      - others: [B,4]
    """
    if loss_name == "mse":
        preds = outputs.squeeze(-1)  # [B]
        target = batch["median_label"].to(device)  # labels in 1..4
        loss = torch.mean((preds - target) ** 2)
        return loss

    logits = outputs
    labels_ce = batch["median_label_ce"].to(device)
    full_dist = batch["full_dist"].to(device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss()(logits, labels_ce)

    pred_probs = torch.softmax(logits, dim=-1)

    if loss_name == "emd_median":
        target_probs = median_one_hot(labels_ce, num_classes=4).to(device)
        return squared_emd_loss_from_probs(pred_probs, target_probs)

    if loss_name == "emd_full":
        return squared_emd_loss_from_probs(pred_probs, full_dist)

    raise ValueError(f"Unknown loss_name: {loss_name}")


def decode_predictions(loss_name, outputs):
    """
    Returns predicted labels in 1..4
    """
    if loss_name == "mse":
        preds = outputs.squeeze(-1).detach().cpu().numpy()
        preds = np.rint(preds)              # round to nearest integer
        preds = np.clip(preds, 1, 4)        # keep within valid label range
        return preds.astype(int).tolist()

    preds = torch.argmax(outputs, dim=-1).detach().cpu().numpy() + 1
    return preds.astype(int).tolist()


def train_epoch(model, loader, optimizer, device, loss_name):
    model.train()
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        token_type_ids = batch["token_type_ids"]
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        loss = compute_loss(loss_name, outputs, batch, device)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, loss_name):
    model.eval()

    pred_labels = []
    gold_labels = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        token_type_ids = batch["token_type_ids"]
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        preds = decode_predictions(loss_name, outputs)
        gold = batch["median_label"].detach().cpu().numpy().astype(int).tolist()

        pred_labels.extend(preds)
        gold_labels.extend(gold)

    metrics = evaluate_batch(pred_labels, gold_labels)
    return metrics["krippendorff_alpha"], metrics["accuracy"], pred_labels


# ----------------------------
# Plotting
# ----------------------------

def save_plots(results, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = {
        "mse": "tab:blue",
        "ce": "tab:orange",
        "emd_median": "tab:green",
        "emd_full": "tab:red"
    }

    for loss_name, metrics in results.items():
        epochs = list(range(1, len(metrics["losses"]) + 1))
        label = loss_name

        ax1.plot(
            epochs, metrics["losses"],
            marker="o", color=colors.get(loss_name, None), label=label
        )
        ax2.plot(
            epochs, metrics["alphas"],
            marker="o", color=colors.get(loss_name, None), label=label
        )

    ax1.set_title("Training Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.set_title("Krippendorff's α per Epoch (English dev)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Krippendorff's α")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "loss_comparison_curves.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot -> {plot_path}")


# ----------------------------
# Run one loss
# ----------------------------

def run_loss(loss_name, model_path, train_data, eval_data, args, device):
    print("\n" + "=" * 70)
    print(f"Loss: {loss_name}")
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

    model = WiCLossComparisonModel(
        model_path=model_path,
        loss_name=loss_name,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    losses = []
    alphas = []
    accs = []

    best_alpha = -1e9

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, loss_name)
        alpha, acc, preds = evaluate(model, eval_loader, device, loss_name)

        losses.append(round(train_loss, 6))
        alphas.append(round(alpha, 6))
        accs.append(round(acc, 6))

        print(
            f"Epoch {epoch + 1:>2}/{args.epochs} | "
            f"loss={train_loss:.4f} | alpha={alpha:.4f} | acc={acc:.4f}"
        )

        if alpha > best_alpha:
            best_alpha = alpha

            torch.save(
                model.state_dict(),
                os.path.join(args.output_dir, f"best_model_{loss_name}.pt")
            )

            with open(
                os.path.join(args.output_dir, f"best_preds_{loss_name}.jsonl"),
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
        description="Compare MSE, CE, EMD-median, and EMD-full on English WiC"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="/fp/projects01/ec403/IN5550/obligatories/2"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="bert-base-cased",
        help="Model to use for the loss comparison"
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

    for loss_name in ["mse", "ce", "emd_median", "emd_full"]:
        metrics = run_loss(loss_name, args.model_path, train_data, eval_data, args, device)
        results[loss_name] = metrics

    save_plots(results, args.output_dir)

    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, "w", encoding="utf8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results -> {results_path}")

    print("\n--- Final Results (last epoch) ---")
    print(f"{'Loss':<12} {'TrainLoss':>10} {'Alpha':>8} {'Acc':>8}")
    print("-" * 44)
    for loss_name, metrics in results.items():
        print(
            f"{loss_name:<12} "
            f"{metrics['losses'][-1]:>10.4f} "
            f"{metrics['alphas'][-1]:>8.4f} "
            f"{metrics['accs'][-1]:>8.4f}"
        )


if __name__ == "__main__":
    main()