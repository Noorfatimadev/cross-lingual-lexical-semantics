import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from utils import write_jsonl
from wic_data import WiCCollator, WiCDataset
from wic_model import WiCTransformerModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_ckpt", required=True)
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def main():
    args = parse_args()
    payload = torch.load(args.model_ckpt, map_location="cpu")
    cfg = payload["config"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    ds = WiCDataset(args.input_path)
    collator = WiCCollator(tokenizer=tokenizer, max_length=cfg.get("max_length", 256))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = WiCTransformerModel(
        model_name_or_path=cfg["model_name_or_path"],
        pooling=cfg["pooling"],
        loss_name=cfg["loss"],
        head_hidden=cfg.get("head_hidden", 256),
        dropout=cfg.get("dropout", 0.2),
    )
    model.load_state_dict(payload["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            raw = batch["raw_batch"]
            batch = to_device(batch, device)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch.get("token_type_ids"),
                target_mask_a=batch["target_mask_a"],
                target_mask_b=batch["target_mask_b"],
            )
            if cfg["loss"] == "mse":
                pred = torch.round(out["score"].squeeze(-1)).clamp(1, 4).long().cpu().tolist()
            else:
                pred = (out["logits"].argmax(dim=-1) + 1).cpu().tolist()

            for ex, pl in zip(raw, pred):
                out_ex = dict(ex)
                out_ex["median_label"] = int(pl)
                rows.append(out_ex)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_path, rows)
    print(f"Saved predictions: {args.output_path}")


if __name__ == "__main__":
    main()
