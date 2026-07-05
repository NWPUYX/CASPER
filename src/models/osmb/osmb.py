"""OSMB (Orthogonal Scene Memory Bank) full module."""

import torch
import torch.nn as nn

from .scene_memory import SceneMemory, create_memory
from .occ_gate import GraphAwareOccGate
from .memory_rw import MemoryRW


class OSMB(nn.Module):
    """Orthogonal Scene Memory Bank (Module 2-1).

    Manages a three-way factored scene memory. It receives scene information
    from MISE, computes occlusion belief, and performs read/write operations.
    """

    def __init__(
        self,
        num_slots: int = 64,
        d_app: int = 128,
        d_mot: int = 64,
        d_sem: int = 128,
        d_out: int = 128,
        d_model: int = None,
        d_task: int = None,
    ):
        super().__init__()

        self.num_slots = num_slots
        self.d_app = d_app
        self.d_mot = d_mot
        self.d_sem = d_sem

        # slot feature dimension; defaults to d_app but can be configured separately
        self.d_model = d_model if d_model is not None else d_app
        # task vector dimension; defaults to d_app but can be configured separately
        self.d_task = d_task if d_task is not None else d_app

        # graph-aware occlusion gate (Novelty 4)
        self.occ_gate = GraphAwareOccGate(d_model=d_app)

        # memory read/write module
        # query = z_task + slot_features.mean => d_task + d_model
        d_query = self.d_task + self.d_model
        self.memory_rw = MemoryRW(
            d_model=self.d_model,
            d_out=d_out,
            d_query=d_query,
            d_app=d_app,
            d_mot=d_mot,
            d_sem=d_sem,
        )

        # per-frame memory context; not a buffer
        self.memory = None

    def reset_memory(self, batch_size: int, device: torch.device):
        """Create a fresh scene memory bank for the given device."""
        self.memory = create_memory(
            num_slots=self.num_slots,
            d_app=self.d_app,
            d_mot=self.d_mot,
            d_sem=self.d_sem,
            device=device,
        )

    def forward(
        self,
        slot_features: torch.Tensor,
        slot_masks: torch.Tensor,
        edge_adj: torch.Tensor,
        z_task: torch.Tensor,
    ) -> tuple:
        """OSMB forward pass."""
        B = slot_features.shape[0]
        device = slot_features.device

        if self.memory is None or self.memory.M_app.device != device:
            self.reset_memory(B, device)

        alpha_occ = self.occ_gate(slot_masks, edge_adj)

        # all three streams use the same aggregated slot feature vector
        x_app = slot_features[:, 0]
        x_mot = slot_features[:, 0]
        x_sem = slot_features[:, 0]

        self.memory = self.memory_rw.write(
            self.memory, x_app, x_mot, x_sem, alpha_occ
        )

        query = torch.cat([z_task, slot_features.mean(dim=1)], dim=-1)
        c_mem = self.memory_rw.read(self.memory, query)

        return c_mem, alpha_occ, self.memory