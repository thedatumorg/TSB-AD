"""A single three-state interval decoder over the residual evidence."""
import torch
from torch import nn
from torch.nn import functional as F


class IntervalNet(nn.Module):
    def __init__(self,width=40):
        super().__init__()
        self.lift = nn.Sequential(nn.Conv1d(34, width, 1), nn.SiLU())
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(input_width, width, 3, padding=1, padding_mode="replicate"),
                nn.SiLU(),
                nn.Conv1d(width, width, 3, padding=1, padding_mode="replicate"),
                nn.SiLU(),
            )
            for input_width in (width, 2 * width, 2 * width, 2 * width)
        )
        self.read = nn.Conv1d(width, 3, 1)
        self.high = nn.Sequential(nn.Conv1d(18, 16, 1), nn.SiLU(), nn.Conv1d(16, 3, 1))

    def forward(self, features):
        # [batch, time, 18] -> [batch, 3, time] logits.
        length = features.shape[1]
        values = features.transpose(1, 2)
        if length % 128:
            values = F.pad(values, (0, -length % 128), mode="replicate")
        hidden = None
        for width, layer in zip((128, 64, 16, 4), self.layers):
            mean = F.avg_pool1d(values, width)
            peak = F.max_pool1d(values[:, :16], width)
            pooled = self.lift(torch.log1p(torch.cat([mean, peak], dim=1)))
            if hidden is not None:
                upsampled = F.interpolate(
                    hidden, size=pooled.shape[-1], mode="linear", align_corners=False
                )
                pooled = torch.cat([pooled, upsampled], dim=1)
            hidden = layer(pooled)
        interval = F.interpolate(
            self.read(hidden), size=values.shape[-1], mode="linear", align_corners=False
        )
        return (self.high(torch.log1p(values)) + interval)[:, :, :length]


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = IntervalNet()
    net.load_state_dict(state["state"])
    return net.eval().requires_grad_(False)
