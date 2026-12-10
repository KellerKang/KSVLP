from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from path_open_clip.loss import mask_contrastive, mask_contrastive_anchor


class UNITeacherStudent(nn.Module):
    """
    Student UNI + EMA Teacher UNI.

    - forward(images): student **CLS** [B, 1024] for VLP.
    - get_local_to_global_loss: see `teacher_target_mode`:
        - ``patch``: student patch j vs teacher patch j (same grid index), InfoNCE.
        - ``mean``: **mean pool** over patch tokens on **both** student and teacher, then one
          InfoNCE on batch (``[B,B]`` logits).
    """

    VALID_TEACHER_MODES = ("patch", "mean")

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        *,
        local_proj_dim: int = 1024,
        temperature: float = 0.07,
        teacher_target_mode: str = "patch",
    ) -> None:
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.temperature = float(temperature)
        if teacher_target_mode not in self.VALID_TEACHER_MODES:
            raise ValueError(f"teacher_target_mode must be one of {self.VALID_TEACHER_MODES}")
        self.teacher_target_mode = teacher_target_mode

        self.local_projector = nn.Linear(1024, local_proj_dim)
        self._cached_student_tokens: torch.Tensor | None = None

        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        self.image_size = getattr(self.student, "image_size", 224)
        self.image_mean = getattr(self.student, "image_mean", (0.485, 0.456, 0.406))
        self.image_std = getattr(self.student, "image_std", (0.229, 0.224, 0.225))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens_s = self._forward_tokens(self.student, images)
        self._cached_student_tokens = tokens_s
        return tokens_s[:, 0, :]

    def _forward_tokens(self, model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        if not hasattr(model, "forward_features"):
            raise RuntimeError("UNI model must implement forward_features to provide patch tokens.")
        x = model.forward_features(images)
        if isinstance(x, (tuple, list)):
            x = x[0]
        if not torch.is_tensor(x) or x.ndim != 3:
            raise RuntimeError(f"Unexpected forward_features output for UNI: type={type(x)}, shape={getattr(x, 'shape', None)}")
        return x

    def _ts_contrastive_loss(
        self,
        logits: torch.Tensor,
        labels_ce: torch.Tensor,
        semantic_group_labels: Optional[np.ndarray],
        device: torch.device,
        *,
        mean_diagonal: bool,
        anchor_positive_col: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standard CE or masked InfoNCE (same semantics as VLP ``mask_contrastive``)."""
        if semantic_group_labels is None:
            return F.cross_entropy(logits, labels_ce)
        if mean_diagonal:
            return mask_contrastive(logits, semantic_group_labels, device)
        assert anchor_positive_col is not None
        return mask_contrastive_anchor(logits, anchor_positive_col, semantic_group_labels, device)

    def get_local_to_global_loss(
        self,
        images: torch.Tensor,
        images_teacher: Optional[torch.Tensor] = None,
        semantic_group_labels: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        tokens_s = self._cached_student_tokens
        if tokens_s is None or tokens_s.device != images.device or tokens_s.shape[0] != images.shape[0]:
            tokens_s = self._forward_tokens(self.student, images)
            self._cached_student_tokens = tokens_s
        if tokens_s.size(-1) != 1024:
            raise RuntimeError(f"Expected UNI token dim 1024, got {tokens_s.size(-1)}")
        patch_s = tokens_s[:, 1:, :]

        img_t = images_teacher if images_teacher is not None else images
        with torch.no_grad():
            tokens_t = self._forward_tokens(self.teacher, img_t)
        patch_t = tokens_t[:, 1:, :]

        if self.teacher_target_mode == "patch":
            q_s = F.normalize(self.local_projector(patch_s), dim=-1)
            if patch_s.shape != patch_t.shape:
                raise RuntimeError(
                    "Student/teacher patch tensors must match for patch mode. "
                    f"student {patch_s.shape}, teacher {patch_t.shape}."
                )
            q_t = F.normalize(self.local_projector(patch_t), dim=-1).detach()
            bsz, n_patches, _ = q_s.shape
            qs = q_s.transpose(0, 1)
            qt = q_t.transpose(0, 1)
            logits = torch.bmm(qs, qt.transpose(1, 2)) / self.temperature
            logits_flat = logits.reshape(-1, bsz)
            labels = torch.arange(bsz, device=images.device).repeat(n_patches)
            R = logits_flat.shape[0]
            pos_col = torch.arange(R, device=images.device) % bsz
            return self._ts_contrastive_loss(
                logits_flat,
                labels,
                semantic_group_labels,
                images.device,
                mean_diagonal=False,
                anchor_positive_col=pos_col,
            )

        if self.teacher_target_mode == "mean":
            # Mean pool over spatial patches on both views, then symmetric global–global InfoNCE
            global_s = patch_s.mean(dim=1)
            global_t = patch_t.mean(dim=1)
            q_s = F.normalize(self.local_projector(global_s), dim=-1)
            q_t = F.normalize(self.local_projector(global_t), dim=-1).detach()
            bsz = q_s.shape[0]
            logits = (q_s @ q_t.T) / self.temperature
            labels = torch.arange(bsz, device=images.device)
            return self._ts_contrastive_loss(
                logits,
                labels,
                semantic_group_labels,
                images.device,
                mean_diagonal=True,
            )

        raise RuntimeError(f"Invalid teacher_target_mode: {self.teacher_target_mode}")

    @torch.no_grad()
    def update_teacher(self, tau: float) -> None:
        tau = float(tau)
        for p_t, p_s in zip(self.teacher.parameters(), self.student.parameters()):
            p_t.data.mul_(tau).add_(p_s.data, alpha=1.0 - tau)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.student, "set_grad_checkpointing"):
            self.student.set_grad_checkpointing(enable)

    def lock(self, *args, **kwargs) -> None:
        if hasattr(self.student, "lock"):
            self.student.lock(*args, **kwargs)
