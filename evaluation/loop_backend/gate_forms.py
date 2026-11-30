"""Single first-pass gate and parameter-free second-pass policies."""
import torch
from torch import nn
from torch.nn import functional as F


class FirstGate(nn.Module):
    def __init__(self, width, eps, kind):
        super().__init__()
        self.kind = kind
        self.eps = eps
        if kind in ("token", "diagonal"):
            self.weight = nn.Parameter(torch.zeros(1, width))
        count = width if kind == "layerscale" else 1
        direct = kind in ("scale", "layerscale")
        initial = torch.sigmoid(torch.tensor(3.)).item() if direct else 3.
        self.bias = nn.Parameter(torch.full((count,), initial))

    def forward(self, state):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else state.dtype
        bias = self.bias.to(dtype)
        if self.kind in ("scale", "layerscale"):
            return bias
        if self.kind == "scalar":
            return bias.sigmoid()
        normalized = F.layer_norm(state, (state.shape[-1],), eps=self.eps)
        if self.kind == "token":
            return F.linear(normalized, self.weight, self.bias).sigmoid()
        if self.kind == "diagonal":
            return (normalized.to(dtype) * self.weight.to(dtype) + bias).sigmoid()
        raise ValueError(self.kind)


def second_update(state, candidate, policy):
    if policy == "full":
        return candidate
    if policy == "half":
        return torch.lerp(state, candidate, 0.5)
    if policy == "fixed":
        # sigmoid(-3) rounded to FP16, exactly the original frozen gate output.
        return torch.lerp(state, candidate, 0.04742431640625)
    raise ValueError(policy)
