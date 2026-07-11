import os
import re
import json
import random
import argparse
from typing import List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from evaluation import evaluate_batch


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    tokens = []
    for match in TOKEN_PATTERN.finditer(text):
        token = match.group(0)
        start, end = match.span()
        tokens.append((token, start, end))
    return tokens


def normalize_token(token: str) -> str:
    return token.lower()


def find_target_token_index(
    tokens_with_spans: List[Tuple[str, int, int]],
    target_start: int,
    target_end: int
) -> int:
    for i, (_, start, end) in enumerate(tokens_with_spans):
        if not (end <= target_start or start >= target_end):
            return i
    raise ValueError(f"Could not find target token for char span ({target_start}, {target_end})")


def extract_context_tokens(
    sentence: str,
    target_start: int,
    target_end: int,
    window_size: int
) -> List[str]:
    tokens_with_spans = tokenize_with_spans(sentence)
    target_idx = find_target_token_index(tokens_with_spans, target_start, target_end)

    left = max(0, target_idx - window_size)
    right = min(len(tokens_with_spans), target_idx + window_size + 1)

    return [normalize_token(tok) for tok, _, _ in tokens_with_spans[left:right]]


def read_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def collect_needed_words(instances: List[Dict], window_size: int) -> set:
    words = set()
    for ex in instances:
        context_a = extract_context_tokens(
            ex["sentence_a"],
            ex["word_indices_a"][0],
            ex["word_indices_a"][1],
            window_size
        )
        context_b = extract_context_tokens(
            ex["sentence_b"],
            ex["word_indices_b"][0],
            ex["word_indices_b"][1],
            window_size
        )
        words.update(context_a)
        words.update(context_b)
    return words


def load_pretrained_embeddings(
    embedding_path: str,
    needed_words: set,
    embedding_dim: int = None
) -> Tuple[Dict[str, torch.Tensor], int]:
    embeddings = {}
    detected_dim = embedding_dim

    with open(embedding_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip().split()

        if len(first_line) == 2 and first_line[0].isdigit() and first_line[1].isdigit():
            detected_dim = int(first_line[1])
        else:
            word = first_line[0]
            values = first_line[1:]
            if detected_dim is None:
                detected_dim = len(values)
            if word in needed_words:
                embeddings[word] = torch.tensor([float(x) for x in values], dtype=torch.float)

        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) < 10:
                continue

            word = parts[0]
            if word not in needed_words:
                continue

            values = parts[1:]
            if detected_dim is None:
                detected_dim = len(values)

            if len(values) != detected_dim:
                continue

            embeddings[word] = torch.tensor([float(x) for x in values], dtype=torch.float)

    if detected_dim is None:
        raise ValueError("Could not detect embedding dimension from embedding file.")

    print(f"Loaded {len(embeddings)} embeddings")
    print(f"Embedding dimension: {detected_dim}")
    return embeddings, detected_dim


class WiCStaticDataset(Dataset):
    def __init__(
        self,
        instances: List[Dict],
        embeddings: Dict[str, torch.Tensor],
        embedding_dim: int,
        window_size: int
    ):
        self.instances = instances
        self.embeddings = embeddings
        self.embedding_dim = embedding_dim
        self.window_size = window_size

    def average_embedding(self, tokens: List[str]) -> torch.Tensor:
        vecs = []
        for tok in tokens:
            if tok in self.embeddings:
                vecs.append(self.embeddings[tok])

        if len(vecs) == 0:
            return torch.zeros(self.embedding_dim, dtype=torch.float)

        return torch.stack(vecs, dim=0).mean(dim=0)

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        ex = self.instances[idx]

        context_a = extract_context_tokens(
            ex["sentence_a"],
            ex["word_indices_a"][0],
            ex["word_indices_a"][1],
            self.window_size
        )
        context_b = extract_context_tokens(
            ex["sentence_b"],
            ex["word_indices_b"][0],
            ex["word_indices_b"][1],
            self.window_size
        )

        vec_a = self.average_embedding(context_a)
        vec_b = self.average_embedding(context_b)

        gold_label = ex["median_label"] - 1

        return {
            "vec_a": vec_a,
            "vec_b": vec_b,
            "label": torch.tensor(gold_label, dtype=torch.long)
        }


def collate_fn(batch):
    vec_a = torch.stack([x["vec_a"] for x in batch], dim=0)
    vec_b = torch.stack([x["vec_b"] for x in batch], dim=0)
    labels = torch.stack([x["label"] for x in batch], dim=0)
    return vec_a, vec_b, labels


class StaticWiCMLP(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        input_dim = embedding_dim * 4

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 4)
        )

    def forward(self, vec_a, vec_b):
        abs_diff = torch.abs(vec_a - vec_b)
        prod = vec_a * vec_b
        x = torch.cat([vec_a, vec_b, abs_diff, prod], dim=1)
        return self.net(x)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_items = 0

    for vec_a, vec_b, labels in loader:
        vec_a = vec_a.to(device)
        vec_b = vec_b.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(vec_a, vec_b)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size

    return total_loss / total_items


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    gold_labels = []
    pred_labels = []

    for vec_a, vec_b, labels in loader:
        vec_a = vec_a.to(device)
        vec_b = vec_b.to(device)

        logits = model(vec_a, vec_b)
        preds = torch.argmax(logits, dim=1).cpu().tolist()

        pred_labels.extend([p + 1 for p in preds])
        gold_labels.extend([y.item() + 1 for y in labels])

    metrics = evaluate_batch(pred_labels, gold_labels)
    return metrics, pred_labels, gold_labels


def save_curves(train_losses, val_alphas, val_accuracies, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss per Epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "train_loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(range(1, len(val_alphas) + 1), val_alphas, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Krippendorff's alpha")
    plt.title("Validation Krippendorff's alpha per Epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "val_alpha_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(range(1, len(val_accuracies) + 1), val_accuracies, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy per Epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "val_accuracy_curve.png"))
    plt.close()


def get_metric_values(metrics: Dict):
    alpha = None
    acc = None

    for k, v in metrics.items():
        key = k.lower()
        if "alpha" in key:
            alpha = v
        if "acc" in key:
            acc = v

    if alpha is None or acc is None:
        raise ValueError(f"Could not find alpha/accuracy in metrics: {metrics}")

    return alpha, acc


def build_default_paths(data_dir: str, lang: str):
    train_folder = f"{lang}_train.jsonl"
    dev_folder = f"{lang}_dev.jsonl"

    train_path = os.path.join(data_dir, train_folder, f"{lang}_train.jsonl")
    valid_path = os.path.join(data_dir, dev_folder, f"{lang}_dev.jsonl")
    return train_path, valid_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default=r"C:\Users\Mike\Desktop\2",
        help="Root dataset directory"
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        help="Language code: en, de, es, ru, zh, no"
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default=None,
        help="Optional manual train path"
    )
    parser.add_argument(
        "--valid_path",
        type=str,
        default=None,
        help="Optional manual validation path"
    )
    parser.add_argument(
        "--embedding_path",
        type=str,
        default=r"C:\Users\Mike\PycharmProjects\NN_NLP\glove.6B.300d.txt",
        help="Path to static embedding file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory"
    )
    parser.add_argument("--window_size", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    set_seed(args.seed)

    if args.train_path is None or args.valid_path is None:
        auto_train_path, auto_valid_path = build_default_paths(args.data_dir, args.lang)
        train_path = auto_train_path if args.train_path is None else args.train_path
        valid_path = auto_valid_path if args.valid_path is None else args.valid_path
    else:
        train_path = args.train_path
        valid_path = args.valid_path

    output_dir = args.output_dir if args.output_dir is not None else f"outputs_static_baseline_{args.lang}"

    print("Using paths:")
    print("Train file:     ", train_path)
    print("Validation file:", valid_path)
    print("Embedding file: ", args.embedding_path)
    print("Output dir:     ", output_dir)

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not os.path.exists(valid_path):
        raise FileNotFoundError(f"Validation file not found: {valid_path}")
    if not os.path.exists(args.embedding_path):
        raise FileNotFoundError(f"Embedding file not found: {args.embedding_path}")

    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_data = read_jsonl(train_path)
    valid_data = read_jsonl(valid_path)

    print(f"Train size: {len(train_data)}")
    print(f"Validation size: {len(valid_data)}")

    needed_words = collect_needed_words(train_data, args.window_size)
    needed_words.update(collect_needed_words(valid_data, args.window_size))
    print(f"Unique needed words: {len(needed_words)}")

    embeddings, embedding_dim = load_pretrained_embeddings(args.embedding_path, needed_words)

    train_dataset = WiCStaticDataset(train_data, embeddings, embedding_dim, args.window_size)
    valid_dataset = WiCStaticDataset(valid_data, embeddings, embedding_dim, args.window_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    model = StaticWiCMLP(
        embedding_dim=embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_losses = []
    val_alphas = []
    val_accuracies = []

    best_alpha = -float("inf")
    best_epoch = -1
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        metrics, pred_labels, gold_labels = evaluate(model, valid_loader, device)

        alpha, acc = get_metric_values(metrics)

        train_losses.append(train_loss)
        val_alphas.append(alpha)
        val_accuracies.append(acc)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_alpha={alpha:.4f} | "
            f"val_acc={acc:.4f}"
        )

        if alpha > best_alpha:
            best_alpha = alpha
            best_epoch = epoch
            best_metrics = metrics

            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))

            with open(os.path.join(output_dir, "best_val_predictions.jsonl"), "w", encoding="utf-8") as f:
                for p in pred_labels:
                    f.write(json.dumps({"median_label": p}) + "\n")

    save_curves(train_losses, val_alphas, val_accuracies, output_dir)

    history = []
    for i in range(len(train_losses)):
        history.append({
            "epoch": i + 1,
            "train_loss": train_losses[i],
            "val_alpha": val_alphas[i],
            "val_accuracy": val_accuracies[i]
        })

    with open(os.path.join(output_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    summary = {
        "language": args.lang,
        "train_path": train_path,
        "valid_path": valid_path,
        "embedding_path": args.embedding_path,
        "best_epoch": best_epoch,
        "best_validation_alpha": best_alpha,
        "best_metrics": best_metrics
    }

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Krippendorff's alpha: {best_alpha:.4f}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()