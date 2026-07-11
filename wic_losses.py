import torch
import torch.nn.functional as F


def squared_emd_loss(logits: torch.Tensor, target_dist: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    cdf_pred = torch.cumsum(probs, dim=-1)
    cdf_target = torch.cumsum(target_dist, dim=-1)
    return ((cdf_pred - cdf_target) ** 2).mean()


def compute_loss(loss_name, outputs, median_label, median_float, target_dist):
    if loss_name == "mse":
        return F.mse_loss(outputs["score"].squeeze(-1), median_float)
    if loss_name == "ce":
        return F.cross_entropy(outputs["logits"], median_label)
    if loss_name == "emd_median":
        one_hot = F.one_hot(median_label, num_classes=4).float()
        return squared_emd_loss(outputs["logits"], one_hot)
    if loss_name == "emd_full":
        return squared_emd_loss(outputs["logits"], target_dist)
    raise ValueError(f"Unknown loss: {loss_name}")
