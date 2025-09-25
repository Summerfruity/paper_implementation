import math
from typing import Tuple

import torch
import torch.nn as nn


def _positional_encoding(x: torch.Tensor, num_freqs: int, include_raw: bool) -> torch.Tensor:
    if num_freqs <= 0:
        return x if include_raw else torch.empty((x.shape[0], 0), device=x.device, dtype=x.dtype)

    freq_bands = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * math.pi
    x_expanded = x.unsqueeze(-1) * freq_bands
    sin_enc = torch.sin(x_expanded)
    cos_enc = torch.cos(x_expanded)
    enc = torch.cat([sin_enc, cos_enc], dim=-1)
    enc = enc.view(x.shape[0], -1)

    if include_raw:
        return torch.cat([x, enc], dim=-1)
    return enc


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    half_angle = 0.5 * angle
    sin_half = torch.sin(half_angle)
    sin_half_over_angle = torch.where(
        angle > 1e-6,
        sin_half / angle,
        0.5 - (angle * angle) / 48.0,
    )
    xyz = axis_angle * sin_half_over_angle
    w = torch.cos(half_angle)
    quat = torch.cat([w, xyz], dim=-1)
    return quat


def quaternion_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-6)


def quaternion_multiply(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    w0, x0, y0, z0 = q.unbind(-1)
    w1, x1, y1, z1 = r.unbind(-1)
    return torch.stack([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ], dim=-1)


def _encoding_dim(num_freqs: int, include_raw: bool) -> int:
    base = 3 if include_raw else 0
    return base + 6 * num_freqs


class ShapeTransformNetwork(nn.Module):
    def __init__(
        self,
        num_freqs: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 3,
        lambda_scale: float = 0.5,
        lambda_rot: float = 0.5,
        max_rot_deg: float = 30.0,
        max_scale_log: float = 0.3,
        include_raw_inputs: bool = True,
        use_viewdir_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lambda_scale = lambda_scale
        self.lambda_rot = lambda_rot
        self.max_rot_rad = math.radians(max_rot_deg)
        self.max_scale_log = max_scale_log
        self.include_raw_inputs = include_raw_inputs
        self.use_viewdir_encoding = use_viewdir_encoding

        position_dim = _encoding_dim(num_freqs, include_raw_inputs)
        if use_viewdir_encoding:
            view_dim = _encoding_dim(num_freqs, include_raw_inputs)
        else:
            view_dim = 3 if include_raw_inputs else 0

        input_dim = position_dim + 3 + 4 + view_dim

        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.scale_head = nn.Linear(in_dim, 3)
        self.rot_head = nn.Linear(in_dim, 3)

    def forward(
        self,
        positions: torch.Tensor,
        log_scales: torch.Tensor,
        rotations: torch.Tensor,
        view_dirs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = positions.view(-1, 3)
        view_dirs = view_dirs.view(-1, 3)
        log_scales = log_scales.view(-1, 3)
        rotations = rotations.view(-1, 4)

        pos_enc = _positional_encoding(positions, self.num_freqs, self.include_raw_inputs)
        if self.use_viewdir_encoding:
            view_enc = _positional_encoding(view_dirs, self.num_freqs, self.include_raw_inputs)
        else:
            view_enc = view_dirs if self.include_raw_inputs else torch.empty((view_dirs.shape[0], 0), device=view_dirs.device, dtype=view_dirs.dtype)

        inputs = torch.cat([pos_enc, log_scales, rotations, view_enc], dim=-1)

        features = self.backbone(inputs)
        delta_scale = torch.tanh(self.scale_head(features)) * self.max_scale_log
        delta_rot = torch.tanh(self.rot_head(features)) * self.max_rot_rad

        scale_multiplier = torch.exp(self.lambda_scale * delta_scale)
        delta_rot_quat = axis_angle_to_quaternion(self.lambda_rot * delta_rot)
        delta_rot_quat = quaternion_normalize(delta_rot_quat)

        return scale_multiplier, delta_rot_quat

