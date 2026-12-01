"""Channel-shared linear RCF, its template ablation and calendar-conditioned variants."""
import torch
from torch import nn

from dataset import CHANNELS, HORIZON, LOOKBACK


class LinearForecast(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.head = nn.Linear(LOOKBACK, HORIZON)
        phases = {"linear": 0, "daily": 24, "weekend": 48, "tue_wed": 48, "weekly": 168}[name]
        self.template = nn.Parameter(torch.zeros(phases, len(CHANNELS))) if phases else None

    def forward(self, x, keys):
        # x and forecasts use [batch, channel, time]; keys use [batch, time].
        mean = x.mean(dim=-1, keepdim=True)
        scale = (x.var(dim=-1, correction=1, keepdim=True) + 1e-5).sqrt()
        residual = (x - mean) / scale
        if self.template is not None:
            aligned = self.template[keys].transpose(1, 2)
            residual = residual - aligned[..., :LOOKBACK]
        prediction = self.head(residual)
        if self.template is not None:
            prediction = prediction + aligned[..., LOOKBACK:]
        return prediction * scale + mean


def naive_forecast(x, name):
    if name == "persistence":
        return x[..., -1:].expand(-1, -1, HORIZON)
    if name == "seasonal24":
        return x[..., -24:].repeat(1, 1, (HORIZON + 23) // 24)[..., :HORIZON]
    raise ValueError(name)
