import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from utils import evaluate_batch, set_seed
from wic_data import WiCCollator, WiCDataset
from wic_losses import compute_loss
from wic_model import WiCTransformerModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_path", required=True)
    p.add_argument("--dev_path", required=True)
    p.add_argument("--model_name_or_path", default="/fp/projects01/ec403/hf_models/mmBERT-base")
    p.add_argument("--pooling", choices=["bos", "target"], default="bos")
    p.add_argument("--loss", choices=["mse", "ce", "emd_median", "emd_full"], default="ce")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze_encoder", action="store_true")
    p.add_argument("--save_dir", default="results")
    p.add_argument("--run_name", default="wic_run")
    return p.parse_args()


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def decode_predictions(loss_name, outputs):
    if loss_name == "mse":
        return torch.round(outputs["score"].squeeze(-1)).clamp(1, 4).long()
    return outputs["logits"].argmax(dim=-1) + 1


def evaluate(model, loader, device, loss_name):
    model.eval()
    losses, pred_all, gold_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids"),
                target_mask_a=batch["target_mask_a"],
                target_mask_b=batch["target_mask_b"],
            )
            if "median_label" in batch:
                loss = compute_loss(
                    loss_name,
                    outputs,
                    batch["median_label"],
                    batch["median_float"],
                    batch["target_dist"],
                )
                losses.append(loss.item())
                pred = decode_predictions(loss_name, outputs)
                pred_all.extend(pred.cpu().tolist())
                gold_all.extend((batch["median_label"] + 1).cpu().tolist())

    metrics = evaluate_batch(pred_all, gold_all) if gold_all else {}
    metrics["loss"] = mean(losses)
    return metrics


def save_history(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.save_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    train_ds = WiCDataset(args.train_path)
    dev_ds = WiCDataset(args.dev_path)

    collator = WiCCollator(tokenizer=tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WiCTransformerModel(
        model_name_or_path=args.model_name_or_path,
        pooling=args.pooling,
        loss_name=args.loss,
        head_hidden=args.head_hidden,
        dropout=args.dropout,
    ).to(device)

    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_alpha = -1e9
    best_state = None
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for batch in train_loader:
            batch = to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids"),
                target_mask_a=batch["target_mask_a"],
                target_mask_b=batch["target_mask_b"],
            )
            loss = compute_loss(
                args.loss,
                outputs,
                batch["median_label"],
                batch["median_float"],
                batch["target_dist"],
            )
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        dev_metrics = evaluate(model, dev_loader, device, args.loss)
        train_loss = mean(batch_losses)
        alpha = dev_metrics.get("krippendorff_alpha", float("nan"))
        acc = dev_metrics.get("accuracy", float("nan"))

        print(
            f"Epoch {ep:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | dev_loss={dev_metrics['loss']:.4f} | "
            f"dev_alpha={alpha:.4f} | dev_acc={acc:.4f}"
        )

        history.append({
            "epoch": ep,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_alpha": alpha,
            "dev_acc": acc,
        })

        if alpha > best_alpha:
            best_alpha = alpha
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = out_dir / "model.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)

    hist_path = out_dir / "history.csv"
    save_history(str(hist_path), history)

    print(f"Saved model: {ckpt_path}")
    print(f"Saved history: {hist_path}")


if __name__ == "__main__":
    main()
