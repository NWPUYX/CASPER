"""Graph-aware occlusion gate (Novelty 4).

Extends alpha_occ from a scalar to a dimension-level vector [d_model]
and makes it depend on graph structure:
    alpha_occ = sigma(MLP([mask_stability, context_entropy, target_degree]))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAwareOccGate(nn.Module):
    """Graph-aware occlusion confidence gate.

    Inputs: slot_masks [B, K, H_f, W_f], edge_adj [B, K, K]
    Output: alpha_occ in [0, 1]^{d_model}
    """

    def __init__(self, d_model: int = 128):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, d_model),
        )

        # cache previous target slot mask per batch for temporal stability
        self.register_buffer("prev_mask", None)

    def forward(
        self,
        slot_masks: torch.Tensor,  # [B, K, H_f, W_f]
        edge_adj: torch.Tensor,    # [B, K, K]
        target_idx: int = 0,
    ) -> torch.Tensor:
        """Compute dimension-level occlusion belief."""
        B, K, H_f, W_f = slot_masks.shape
        device = slot_masks.device

        # 1. mask frame-difference stability
        target_mask = slot_masks[:, target_idx]  # [B, H_f, W_f]

        if (
            self.prev_mask is not None
            and self.prev_mask.shape[0] == B
            and self.prev_mask.shape[-2:] == target_mask.shape[-2:]
        ):
            prev = self.prev_mask
            sim = F.cosine_similarity(
                target_mask.reshape(B, -1),
                prev.reshape(B, -1),
                dim=-1,
            )  # [B]
            mask_stability = 1.0 - sim
        else:
            mask_stability = torch.zeros(B, device=device)

        # 2. target node degree (connectivity)
        target_edges = edge_adj[:, target_idx]  # [B, K]
        diag_mask = torch.eye(K, device=device)
        target_edges = target_edges * (1.0 - diag_mask[target_idx].unsqueeze(0))
        degree = target_edges.sum(dim=-1)
        degree = degree / (K - 1)

        # 3. topology entropy approximated by degree
        entropy = degree

        # 4. fuse [B, 3] -> [B, d_model]
        feat = torch.stack([mask_stability, degree, entropy], dim=-1)
        alpha_raw = self.fc(feat)
        alpha_occ = torch.sigmoid(alpha_raw)

        # cache per-batch previous masks
        self.prev_mask = target_mask.detach().clone()

        return alpha_occ