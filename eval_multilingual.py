import argparse
import csv

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from utils import evaluate_batch
from wic_data import WiCCollator, WiCDataset
from wic_model import WiCTransformerModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_ckpt", required=True)
    p.add_argument("--dev_paths", nargs="+", required=True, help="lang=path entries")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_csv", required=True)
    return p.parse_args()


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def eval_one(model, loader, device, loss_name):
    model.eval()
    pred_all, gold_all = [], []
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids"),
                target_mask_a=batch["target_mask_a"],
                target_mask_b=batch["target_mask_b"],
            )
            if loss_name == "mse":
                pred = torch.round(out["score"].squeeze(-1)).clamp(1, 4).long()
            else:
                pred = out["logits"].argmax(dim=-1) + 1
            pred_all.extend(pred.cpu().tolist())
            if "median_label" in batch:
                gold_all.extend((batch["median_label"] + 1).cpu().tolist())
    return evaluate_batch(pred_all, gold_all)


def main():
    args = parse_args()
    payload = torch.load(args.model_ckpt, map_location="cpu")
    cfg = payload["config"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    model = WiCTransformerModel(
        model_name_or_path=cfg["model_name_or_path"],
        pooling=cfg["pooling"],
        loss_name=cfg["loss"],
        head_hidden=cfg["head_hidden"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(payload["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    rows = []
    for spec in args.dev_paths:
        lang, path = spec.split("=", 1)
        ds = WiCDataset(path)
        collator = WiCCollator(tokenizer=tokenizer, max_length=cfg["max_length"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

        m = eval_one(model, loader, device, cfg["loss"])
        rows.append(
            {
                "lang": lang,
                "krippendorff_alpha": m.get("krippendorff_alpha"),
                "accuracy": m.get("accuracy"),
            }
        )
        print(f"{lang}: alpha={rows[-1]['krippendorff_alpha']:.4f} acc={rows[-1]['accuracy']:.4f}")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "krippendorff_alpha", "accuracy"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
