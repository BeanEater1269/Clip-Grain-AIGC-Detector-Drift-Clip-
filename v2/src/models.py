"""
The classifier head that sits on the frozen CLIP embedding.

ConcatClassifier: [CLIP embedding ; z-scored signals] -> 3-layer MLP -> one logit.
With signal_dim=0 it IS the plain-CLIP baseline (v1's BaseClassifier had identical
math), so v2 has one class instead of two. state_dict keys (net.0/2/4) match v1, so v1
checkpoints load unchanged -- see scripts/utils/import_v1_run.py.

FiLM was dropped in v2 (lost to concat on robustness in v1's ablation).
"""
import torch
import torch.nn as nn


class ConcatClassifier(nn.Module):
    def __init__(self, clip_dim: int, signal_dim: int = 0, hidden_dim: int = 128):
        super().__init__()
        self.signal_dim = signal_dim
        self.net = nn.Sequential(
            nn.Linear(clip_dim + signal_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, emb: torch.Tensor, signals: torch.Tensor | None = None) -> torch.Tensor:
        if self.signal_dim:
            emb = torch.cat([emb, signals], dim=-1)
        return self.net(emb).squeeze(-1)  # logit


@torch.no_grad()
def score_grid(model: nn.Module, emb, sig, device: str, bs: int = 8192):
    """P(fake) for an (n_img, n_variant, D) embedding grid + (n_img, n_variant, S)
    normalized signals (numpy or torch). Returns numpy (n_img, n_variant)."""
    was_training = model.training
    model.eval()
    emb, sig = torch.as_tensor(emb), torch.as_tensor(sig)
    n, v = emb.shape[:2]
    e, s = emb.reshape(n * v, emb.shape[-1]), sig.reshape(n * v, sig.shape[-1])
    out = []
    for i in range(0, n * v, bs):
        se = s[i:i + bs].to(device) if s.shape[1] else None
        out.append(torch.sigmoid(model(e[i:i + bs].to(device), se)).cpu())
    model.train(was_training)
    return torch.cat(out).numpy().reshape(n, v)
