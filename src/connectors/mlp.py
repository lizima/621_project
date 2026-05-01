"""MLP connector: encoder hidden states → LLM input embedding.

Optionally pools the time dimension first (useful for CLAP, whose 1024
fixed-length frames otherwise dominate the LLM context).
"""

from __future__ import annotations

import torch
from torch import nn

_ACT = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
}


class MLPConnector(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        inner_dim: int = 4096,
        num_layers: int = 2,
        activation: str = "gelu",
        dropout: float = 0.0,
        pool: str = "none",
        pool_stride: int = 1,
        output_norm: str = "none",
    ):
        super().__init__()
        if pool not in {"none", "mean", "conv1d"}:
            raise ValueError(f"unknown pool={pool!r}")
        if output_norm not in {"none", "layernorm", "rmsnorm"}:
            raise ValueError(f"unknown output_norm={output_norm!r}")
        Act = _ACT.get(activation)
        if Act is None:
            raise ValueError(f"unknown activation={activation!r}; expected one of {list(_ACT)}")

        self.pool = pool
        self.pool_stride = int(pool_stride)
        if pool == "conv1d":
            assert self.pool_stride > 1
            self.time_pool = nn.Conv1d(
                in_dim, in_dim,
                kernel_size=self.pool_stride,
                stride=self.pool_stride,
                padding=0,
            )
        else:
            self.time_pool = None  # mean uses functional avg_pool1d

        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(max(0, num_layers - 1)):
            layers += [nn.Linear(d, inner_dim), Act()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            d = inner_dim
        layers += [nn.Linear(d, out_dim)]
        self.mlp = nn.Sequential(*layers)

        if output_norm == "layernorm":
            self.output_norm = nn.LayerNorm(out_dim)
        elif output_norm == "rmsnorm":
            self.output_norm = nn.RMSNorm(out_dim)
        else:
            self.output_norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim)
        if self.pool == "conv1d":
            x = self.time_pool(x.transpose(1, 2)).transpose(1, 2).contiguous()
        elif self.pool == "mean" and self.pool_stride > 1:
            x = nn.functional.avg_pool1d(
                x.transpose(1, 2),
                kernel_size=self.pool_stride,
                stride=self.pool_stride,
            ).transpose(1, 2).contiguous()
        x = self.mlp(x)
        x = self.output_norm(x)
        return x
