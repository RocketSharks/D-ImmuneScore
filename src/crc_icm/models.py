from __future__ import annotations

import torch
from torch import nn


class LinearRiskModel(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]
    log_cumsum_hazard = torch.logcumsumexp(risk, dim=0)
    observed = event > 0
    if observed.sum() == 0:
        return torch.zeros((), dtype=risk.dtype, device=risk.device)
    return -torch.mean(risk[observed] - log_cumsum_hazard[observed])


def concordance_index(time: torch.Tensor, event: torch.Tensor, risk: torch.Tensor) -> float:
    t = time.detach().cpu().float()
    e = event.detach().cpu().float()
    r = risk.detach().cpu().float()
    concordant = 0.0
    comparable = 0.0
    n = len(t)
    for i in range(n):
        if e[i] <= 0:
            continue
        for j in range(n):
            if t[i] < t[j]:
                comparable += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif r[i] == r[j]:
                    concordant += 0.5
    return float(concordant / comparable) if comparable else 0.0


def binary_auc(y_true: torch.Tensor, logits: torch.Tensor) -> float:
    y = y_true.detach().cpu().float()
    scores = logits.detach().cpu().float()
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.0
    greater = (pos[:, None] > neg[None, :]).float().sum()
    equal = (pos[:, None] == neg[None, :]).float().sum()
    return float((greater + 0.5 * equal) / (pos.numel() * neg.numel()))


def binary_metrics(y_true: torch.Tensor, logits: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits.detach().cpu())
    y = y_true.detach().cpu().float()
    pred = (probs >= 0.5).float()
    acc = float((pred == y).float().mean().item()) if y.numel() else 0.0
    pos_mask = y == 1
    neg_mask = y == 0
    sens = float((pred[pos_mask] == 1).float().mean().item()) if pos_mask.any() else 0.0
    spec = float((pred[neg_mask] == 0).float().mean().item()) if neg_mask.any() else 0.0
    return {
        "auc": binary_auc(y, logits),
        "accuracy": acc,
        "balanced_accuracy": (sens + spec) / 2.0,
        "sensitivity": sens,
        "specificity": spec,
    }
