"""Small PyTorch residual models used by the third-task engines.

The fallback engines are deliberately dependency-light and deterministic.  When
a trained checkpoint is configured they use these compact temporal networks:

* field / occupancy: 1-D dilated temporal encoder, horizon mean + log-scale;
* track: GRU encoder over the lookback displacement sequence, horizon * 2
  coordinates.

Checkpoints contain only tensors and JSON-compatible metadata, so they can be
loaded with ``weights_only=True``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class TemporalResidualNet(nn.Module):
    """Encode a short history and predict a horizon mean and log scale.

    Input channels are ``[value - anchor, mask]``.  The predicted mean is a
    residual relative to the last observed value (the anchor); the caller adds
    it back.  The output layout is ``[horizon means, horizon log-scales]``.
    """

    def __init__(
        self,
        history_steps: int,
        horizon_steps: int = 5,
        hidden: int = 64,
        layers: int = 3,
        in_channels: int = 2,
    ):
        super().__init__()
        self.history_steps = int(history_steps)
        self.horizon_steps = int(horizon_steps)
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.layers = int(layers)
        convs: list[nn.Module] = []
        ch = self.in_channels
        for index in range(self.layers):
            dilation = 2 ** index
            convs.append(nn.Conv1d(ch, self.hidden, kernel_size=3, padding=dilation, dilation=dilation))
            convs.append(nn.ReLU())
            convs.append(nn.GroupNorm(1, self.hidden))
            ch = self.hidden
        self.encoder = nn.Sequential(*convs)
        self.head = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.horizon_steps * 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, channels, history)
        z = self.encoder(x)
        pooled = torch.cat((z.mean(dim=-1), z[:, :, -1]), dim=1)
        out = self.head(pooled)
        mean = out[:, : self.horizon_steps]
        log_scale = out[:, self.horizon_steps :].clamp(-3.0, 3.0)
        return mean, log_scale


class TrackSequenceNet(nn.Module):
    """GRU over anchor-relative track displacements."""

    def __init__(
        self,
        lookback: int = 12,
        horizon_steps: int = 60,
        hidden: int = 64,
        in_channels: int = 3,
    ):
        super().__init__()
        self.lookback = int(lookback)
        self.horizon_steps = int(horizon_steps)
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.gru = nn.GRU(self.in_channels, self.hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.horizon_steps * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, lookback, 3) -> (B, horizon, 2), in scale units relative to anchor
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(last).view(-1, self.horizon_steps, 2)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    kind: str,
    model_config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "ctp3-model-v1",
            "kind": kind,
            "model_config": model_config,
            "metadata": metadata or {},
            "state_dict": model.cpu().state_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "state_dict" not in saved:
        raise ValueError(f"not a ctp3 model checkpoint: {path}")
    return saved


def build_model(saved: dict[str, Any]) -> nn.Module:
    kind = saved.get("kind")
    cfg = dict(saved.get("model_config") or {})
    if kind in ("field", "occupancy"):
        return TemporalResidualNet(
            history_steps=int(cfg["history_steps"]),
            horizon_steps=int(cfg.get("horizon_steps", 5)),
            hidden=int(cfg.get("hidden", 64)),
            layers=int(cfg.get("layers", 3)),
        )
    if kind == "track":
        return TrackSequenceNet(
            lookback=int(cfg.get("lookback", 12)),
            horizon_steps=int(cfg.get("horizon_steps", 60)),
            hidden=int(cfg.get("hidden", 64)),
        )
    raise ValueError(f"unsupported model kind: {kind!r}")


def load_model(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    saved = load_checkpoint(path)
    model = build_model(saved)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved
