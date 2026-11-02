"""
Neural network architecture definitions for EfficientAD anomaly detection.

Matches the exact architecture used in Phase A (RadImageNet Teacher Distillation)
and Phase B (EfficientAD Student & Autoencoder Training on BMAD Brain MRI).
Reference: Batzner et al. (2024), "EfficientAD: Accurate Visual Anomaly Detection
at Millisecond-Level Latencies", WACV 2024.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_pdn_small(out_channels: int = 384, padding: bool = False) -> nn.Sequential:
    """Construct the Patch Description Network (PDN-Small) with 4 convolutional layers."""
    pad = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 128, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=pad),
        nn.Conv2d(128, 256, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=pad),
        nn.Conv2d(256, 256, kernel_size=3, padding=pad),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, out_channels, kernel_size=4),
    )


def get_pdn_medium(out_channels: int = 384, padding: bool = False) -> nn.Sequential:
    """Construct the Patch Description Network (PDN-Medium) with 6 convolutional layers."""
    pad = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 256, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=pad),
        nn.Conv2d(256, 512, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=pad),
        nn.Conv2d(512, 512, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, 512, kernel_size=3, padding=pad),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, out_channels, kernel_size=4),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
    )


def get_autoencoder(out_channels: int = 384, padding: bool = False) -> nn.Sequential:
    """Construct the lightweight convolutional Autoencoder for global context reconstruction."""
    layers: list[nn.Module] = []
    channels = [3, 32, 32, 64, 64, 64]
    for in_ch, out_ch in zip(channels[:-1], channels[1:]):
        layers.extend(
            [
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.ReLU(inplace=True),
            ]
        )
    layers.append(nn.Conv2d(64, 64, kernel_size=8))

    final_size = 64 if padding else 56
    sizes = [3, 8, 15, 32, 63, 127, final_size]
    for size in sizes:
        conv_kernel, conv_pad = (3, 1) if size == final_size else (4, 2)
        layers.extend(
            [
                nn.Upsample(size=size, mode="bilinear", align_corners=False),
                nn.Conv2d(64, 64, kernel_size=conv_kernel, padding=conv_pad),
                nn.ReLU(inplace=True),
            ]
        )
        if size != final_size:
            layers.append(nn.Dropout(0.2))

    layers.append(nn.Conv2d(64, out_channels, kernel_size=3, padding=1))
    return nn.Sequential(*layers)


class EfficientAD(nn.Module):
    """
    Hybrid Student-Teacher and Autoencoder network for medical anomaly detection.

    Computes both local structural discrepancy maps (Student-Teacher) and global
    contextual discrepancy maps (Student-Autoencoder).
    """

    def __init__(
        self,
        out_channels: int = 384,
        model_size: str = "small",
        padding: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.model_size = model_size
        self.padding = padding

        pdn_builder = get_pdn_medium if model_size == "medium" else get_pdn_small
        self.teacher = pdn_builder(out_channels, padding=padding)
        self.student = pdn_builder(2 * out_channels, padding=padding)
        self.autoencoder = get_autoencoder(out_channels, padding=padding)

        for param in self.teacher.parameters():
            param.requires_grad = False

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.teacher.eval()
        with torch.no_grad():
            t_out = self.teacher(x)
        s_out = self.student(x)
        ae_out = self.autoencoder(x)
        return t_out, s_out, ae_out

    @torch.no_grad()
    def anomaly_maps(
        self,
        x: torch.Tensor,
        teacher_mean: torch.Tensor,
        teacher_std: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute spatial anomaly maps for Student-Teacher and Autoencoder branches."""
        t_out, s_out, ae_out = self.forward(x)
        norm_teacher = (t_out - teacher_mean) / (teacher_std + 1e-12)
        st_diff = (
            (norm_teacher - s_out[:, : self.out_channels])
            .pow(2)
            .mean(dim=1, keepdim=True)
        )
        ae_diff = (
            (ae_out - s_out[:, self.out_channels :])
            .pow(2)
            .mean(dim=1, keepdim=True)
        )

        if not self.padding:
            st_diff = F.pad(st_diff, (4, 4, 4, 4))
            ae_diff = F.pad(ae_diff, (4, 4, 4, 4))

        target_size = x.shape[-2:]
        st_map = F.interpolate(
            st_diff, size=target_size, mode="bilinear", align_corners=False
        )
        ae_map = F.interpolate(
            ae_diff, size=target_size, mode="bilinear", align_corners=False
        )
        return st_map, ae_map

