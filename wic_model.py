import os
import torch

# Disable torch.compile for this environment (avoids triton dependency issues)
if os.environ.get("NO_TORCH_COMPILE", "1") == "1":
    def _compile_noop(fn=None, *args, **kwargs):
        if fn is None:
            def deco(f):
                return f
            return deco
        return fn
    torch.compile = _compile_noop  # type: ignore[attr-defined]

import torch.nn as nn
from transformers import AutoModel


def _masked_mean(hidden, mask, fallback):
    denom = mask.sum(dim=1, keepdim=True)
    safe = denom > 0
    denom = denom.clamp_min(1.0)
    pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
    return torch.where(safe, pooled, fallback)


class WiCTransformerModel(nn.Module):
    def __init__(self, model_name_or_path, pooling="bos", loss_name="ce", head_hidden=256, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        self.pooling = pooling
        self.loss_name = loss_name

        enc_dim = self.encoder.config.hidden_size
        head_in = enc_dim if pooling == "bos" else enc_dim * 2

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1 if loss_name == "mse" else 4),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None, target_mask_a=None, target_mask_b=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        out = self.encoder(**kwargs)
        hidden = out.last_hidden_state

        if self.pooling == "bos":
            rep = hidden[:, 0, :]
        else:
            fallback = hidden[:, 0, :]
            rep_a = _masked_mean(hidden, target_mask_a, fallback)
            rep_b = _masked_mean(hidden, target_mask_b, fallback)
            rep = torch.cat([rep_a, rep_b], dim=-1)

        pred = self.head(rep)
        if self.loss_name == "mse":
            return {"score": pred}
        return {"logits": pred}
