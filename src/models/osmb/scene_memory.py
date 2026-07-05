"""Scene memory data structure for OSMB (differentiable rolling update)."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class SceneMemory:
    """Orthogonal scene memory bank.

    Holds three parallel memory streams:
        M_app: appearance memory [N, d_app]
        M_mot: motion memory      [N, d_mot]
        M_sem: semantic memory    [N, d_sem]

    N = number of slots (default 64)
    """
    M_app: torch.Tensor          # [N, d_app]
    M_mot: torch.Tensor          # [N, d_mot]
    M_sem: torch.Tensor          # [N, d_sem]

    age: Optional[torch.Tensor] = None     # [N] slot ages for LRU eviction
    write_ptr: int = 0           # next slot to write

    def __post_init__(self):
        if self.age is None:
            self.age = torch.zeros(
                self.M_app.shape[0],
                dtype=torch.long,
                device=self.M_app.device,
            )

    def to(self, device: torch.device) -> "SceneMemory":
        return SceneMemory(
            M_app=self.M_app.to(device),
            M_mot=self.M_mot.to(device),
            M_sem=self.M_sem.to(device),
            age=self.age.to(device) if self.age is not None else None,
            write_ptr=self.write_ptr,
        )

    @property
    def num_slots(self) -> int:
        return self.M_app.shape[0]

    @property
    def d_app(self) -> int:
        return self.M_app.shape[-1]

    @property
    def d_mot(self) -> int:
        return self.M_mot.shape[-1]

    @property
    def d_sem(self) -> int:
        return self.M_sem.shape[-1]


def _replace_row(M: torch.Tensor, idx: int, new_row: torch.Tensor) -> torch.Tensor:
    """Replace row idx of 2-D tensor with new_row without in-place mutation."""
    if new_row.dim() == 1:
        new_row = new_row.unsqueeze(0)
    parts = []
    if idx > 0:
        parts.append(M[:idx])
    parts.append(new_row)
    if idx + 1 < M.shape[0]:
        parts.append(M[idx + 1:])
    return torch.cat(parts, dim=0)


def _replace_row_1d(M: torch.Tensor, idx: int, value) -> torch.Tensor:
    """Replace element idx of 1-D tensor without in-place mutation."""
    parts = []
    if idx > 0:
        parts.append(M[:idx])
    parts.append(torch.tensor([value], dtype=M.dtype, device=M.device))
    if idx + 1 < M.shape[0]:
        parts.append(M[idx + 1:])
    return torch.cat(parts, dim=0)


def create_memory(
    num_slots: int = 64,
    d_app: int = 128,
    d_mot: int = 64,
    d_sem: int = 128,
    device: torch.device = torch.device("cpu"),
) -> SceneMemory:
    """Create an empty scene memory bank on the requested device."""
    return SceneMemory(
        M_app=torch.zeros(num_slots, d_app, device=device),
        M_mot=torch.zeros(num_slots, d_mot, device=device),
        M_sem=torch.zeros(num_slots, d_sem, device=device),
        age=torch.zeros(num_slots, dtype=torch.long, device=device),
        write_ptr=0,
    )