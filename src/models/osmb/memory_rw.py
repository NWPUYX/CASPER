"""Memory read/write operations (vectorised implementation of Eq. 4)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .scene_memory import SceneMemory


class MemoryRW(nn.Module):
    """Gated write + cross-attention read memory module."""

    def __init__(self, d_model: int = 128, d_out: int = 128, d_query: int = None,
                 d_app: int = None, d_mot: int = None, d_sem: int = None):
        super().__init__()

        # memory stream dimensions
        self.d_app = d_app if d_app is not None else d_model
        self.d_mot = d_mot if d_mot is not None else 64
        self.d_sem = d_sem if d_sem is not None else d_model

        # read query projections (query dim may differ from memory dim)
        self.d_query = d_query if d_query is not None else d_model
        self.query_proj_app = nn.Linear(self.d_query, self.d_app)
        self.query_proj_mot = nn.Linear(self.d_query, self.d_mot)
        self.query_proj_sem = nn.Linear(self.d_query, self.d_sem)

        # cross-attention read
        self.read_proj = nn.Linear(self.d_app + self.d_mot + self.d_sem, d_out)

        # self-recurrent predictor Ppre (fills motion stream under occlusion)
        self.predictor = nn.Sequential(
            nn.Linear(self.d_mot, 128),
            nn.ReLU(),
            nn.Linear(128, self.d_mot),
        )

        # write projections
        self.app_proj = nn.Linear(d_model, self.d_app)
        self.mot_proj = nn.Linear(d_model, self.d_mot)
        self.sem_proj = nn.Linear(d_model, self.d_sem)

        # alpha_occ projection: map OSMB gate output dim d_app to each stream dim
        self.alpha_app_proj = nn.Linear(self.d_app, self.d_app)
        self.alpha_mot_proj = nn.Linear(self.d_app, self.d_mot)
        self.alpha_sem_proj = nn.Linear(self.d_app, self.d_sem)

        # fallback cached adapter for mismatched dims
        self._adapt_modules = nn.ModuleDict()

    def _get_adapt(self, in_dim: int, out_dim: int, key: str, device=None) -> nn.Module:
        """Create and cache linear adapter from in_dim to out_dim on demand."""
        if in_dim == out_dim:
            return nn.Identity()
        name = f"{key}_{in_dim}_{out_dim}"
        if name not in self._adapt_modules:
            self._adapt_modules[name] = nn.Linear(in_dim, out_dim)
            if device is not None:
                self._adapt_modules[name] = self._adapt_modules[name].to(device)
        return self._adapt_modules[name]

    def _adapt(self, x: torch.Tensor, proj: nn.Linear, target_dim: int) -> torch.Tensor:
        """Project input feature to target dim; prefer registered proj, else cached adapter."""
        in_dim = x.shape[-1]
        if in_dim == proj.in_features:
            return proj(x)
        if in_dim == target_dim:
            return x
        return self._get_adapt(in_dim, target_dim, "adapt", device=x.device)(x)

    def read(
        self,
        memory: 'SceneMemory',
        query: torch.Tensor,       # [B, d_query]
    ) -> torch.Tensor:
        """Read context from scene memory."""
        B, d_query = query.shape
        device = query.device

        readouts = []
        for M, q_proj in [
            (memory.M_app, self.query_proj_app),
            (memory.M_mot, self.query_proj_mot),
            (memory.M_sem, self.query_proj_sem),
        ]:
            N, d_each = M.shape

            # scaled dot-product attention over memory slots
            q = q_proj(query)
            attn = torch.matmul(
                q.unsqueeze(1),
                M.T.unsqueeze(0).expand(B, -1, -1),
            ) / (d_each ** 0.5)
            attn = F.softmax(attn, dim=-1)

            context = torch.matmul(
                attn,
                M.unsqueeze(0).expand(B, -1, -1),
            ).squeeze(1)
            readouts.append(context)

        # concatenate and project
        c_mem = self.read_proj(torch.cat(readouts, dim=-1))  # [B, d_out]
        return c_mem

    def _replace_row(self, M: torch.Tensor, idx: int, new_row: torch.Tensor) -> torch.Tensor:
        """Replace row idx without in-place mutation."""
        if new_row.dim() == 1:
            new_row = new_row.unsqueeze(0)
        parts = []
        if idx > 0:
            parts.append(M[:idx])
        parts.append(new_row)
        if idx + 1 < M.shape[0]:
            parts.append(M[idx + 1:])
        return torch.cat(parts, dim=0)

    def _replace_row_1d(self, M: torch.Tensor, idx: int, value) -> torch.Tensor:
        """Replace element idx of 1-D tensor without in-place mutation."""
        parts = []
        if idx > 0:
            parts.append(M[:idx])
        parts.append(torch.tensor([value], dtype=M.dtype, device=M.device))
        if idx + 1 < M.shape[0]:
            parts.append(M[idx + 1:])
        return torch.cat(parts, dim=0)

    def write(
        self,
        memory: 'SceneMemory',
        x_app: torch.Tensor,       # [B, d_model]
        x_mot: torch.Tensor,       # [B, d_model]
        x_sem: torch.Tensor,       # [B, d_model]
        alpha_occ: torch.Tensor,   # [B, d_model]
        lambda_task: float = 0.8,
    ) -> 'SceneMemory':
        """Gated write into memory (improved Eq. 4), returns a new SceneMemory.

        Formula:
            M_d[t] = (1 - alpha*lambda) * M_d[t-1]
                   + lambda * (1 - alpha) * x
                   + alpha * Ppre(M_d[t-1])

        Batch updates are averaged into a single slot update because
        SceneMemory is a shared bank per sequence, not per sample.
        """
        B = x_app.shape[0]
        device = x_app.device
        N = memory.num_slots
        ptr = memory.write_ptr

        # project inputs to each memory stream dimension
        x_app_proj = self._adapt(x_app, self.app_proj, self.d_app)
        x_mot_proj = self._adapt(x_mot, self.mot_proj, self.d_mot)
        x_sem_proj = self._adapt(x_sem, self.sem_proj, self.d_sem)

        # alpha_occ from OSMB gate is usually [B, d_app]; reshape and project
        alpha_in = alpha_occ.reshape(B, -1)  # [B, d_alpha_src]
        d_alpha = alpha_in.shape[-1]

        alpha_app = (
            self.alpha_app_proj(alpha_in)
            if d_alpha == self.d_app
            else self._get_adapt(d_alpha, self.d_app, "alpha_app", device=alpha_in.device)(alpha_in)
        )
        alpha_mot = self._get_adapt(d_alpha, self.d_mot, "alpha_mot", device=alpha_in.device)(alpha_in)
        alpha_sem = self._get_adapt(d_alpha, self.d_sem, "alpha_sem", device=alpha_in.device)(alpha_in)

        # keep gate values in [0, 1]
        alpha_app = torch.sigmoid(alpha_app)
        alpha_mot = torch.sigmoid(alpha_mot)
        alpha_sem = torch.sigmoid(alpha_sem)

        # compute new slot content for each stream, averaged over batch
        M_app_new, M_mot_new, M_sem_new = None, None, None
        for name, x, M, alpha_stream, alpha_scale in [
            ("M_app", x_app_proj, memory.M_app, alpha_app, 1.0),
            ("M_mot", x_mot_proj, memory.M_mot, alpha_mot, 0.5),
            ("M_sem", x_sem_proj, memory.M_sem, alpha_sem, 0.3),
        ]:
            alpha = alpha_stream * alpha_scale  # [B, d]

            gate_write = (1.0 - alpha * lambda_task)
            gate_input = lambda_task * (1.0 - alpha)

            M_cur = M[ptr:ptr + 1]  # [1, d]

            if name == "M_mot":
                M_pred = self.predictor(M_cur)  # [1, d_mot]
                gate_predict = alpha
                M_new = gate_write * M_cur + gate_input * x + gate_predict * M_pred
            else:
                M_new = gate_write * M_cur + gate_input * x

            # aggregate batch into a single slot update
            M_new = M_new.mean(dim=0, keepdim=True)  # [1, d]
            if name == "M_app":
                M_app_new = M_new
            elif name == "M_mot":
                M_mot_new = M_new
            else:
                M_sem_new = M_new

        # build new memory tensors without in-place mutation
        M_app = self._replace_row(memory.M_app, ptr, M_app_new)
        M_mot = self._replace_row(memory.M_mot, ptr, M_mot_new)
        M_sem = self._replace_row(memory.M_sem, ptr, M_sem_new)
        age = self._replace_row_1d(memory.age, ptr, memory.age.max().item() + 1)

        return SceneMemory(
            M_app=M_app,
            M_mot=M_mot,
            M_sem=M_sem,
            age=age,
            write_ptr=(ptr + 1) % N,
        )
