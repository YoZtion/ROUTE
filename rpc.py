from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn


class RPCAdapter(nn.Module):
    def __init__(
        self,
        dim: int = 1024,
        hidden_dim: int = 256,
        beta: float = 0.1,
        dropout: float = 0.1,
        num_layers: int = 23,
        adapter_layers: str = "all",
        architecture: str = "bottleneck_layernorm",
    ):
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.beta = float(beta)
        self.dropout = float(dropout)
        self.num_layers = int(num_layers)
        self.adapter_layers = adapter_layers
        self.architecture = architecture
        if self.architecture in {"bottleneck_layernorm", "bottleneck-layernorm", "legacy"}:
            self.norm = nn.LayerNorm(self.dim)
        elif self.architecture in {"small", "medium"}:
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unsupported RPC architecture={self.architecture}")
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.dim),
        )
        self.register_buffer("layer_mask", self._make_layer_mask(), persistent=False)

    def _make_layer_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.num_layers, dtype=torch.float32)
        if self.adapter_layers == "all":
            mask[:] = 1.0
        elif self.adapter_layers == "midlate":
            mask[self.num_layers // 3 :] = 1.0
        elif self.adapter_layers == "late":
            mask[(self.num_layers * 2) // 3 :] = 1.0
        else:
            raise ValueError(f"Unsupported adapter_layers={self.adapter_layers}")
        return mask.view(1, self.num_layers, 1)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        residual = self.mlp(self.norm(delta))
        return delta + self.beta * residual * self.layer_mask.to(delta.device, dtype=delta.dtype)


def build_rpc_adapter_from_meta(meta: Dict[str, object]) -> RPCAdapter:
    return RPCAdapter(
        dim=int(meta.get("dim", 1024)),
        hidden_dim=int(meta.get("hidden_dim", 256)),
        beta=float(meta.get("beta", 0.1)),
        dropout=float(meta.get("dropout", 0.1)),
        num_layers=int(meta.get("num_layers", 23)),
        adapter_layers=str(meta.get("adapter_layers", "all")),
        architecture=str(meta.get("architecture", "legacy")),
    )


def load_rpc_adapter(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[RPCAdapter, Dict[str, object]]:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    meta = dict(checkpoint.get("meta", {}))
    adapter = build_rpc_adapter_from_meta(meta)
    adapter.load_state_dict(checkpoint["adapter_state_dict"])
    adapter.to(device).eval()
    return adapter, meta
