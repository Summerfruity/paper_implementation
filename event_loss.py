from typing import Tuple

import torch


def rgb_to_log_intensity(images: torch.Tensor, rgb2gray: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    gray = torch.sum(images * rgb2gray, dim=-3, keepdim=True).clamp(min=eps)
    return torch.log(gray)


def _estimate_event_bins(
    log_intensity_pair: Tuple[torch.Tensor, torch.Tensor],
    threshold: float,
) -> torch.Tensor:
    start_log, end_log = log_intensity_pair
    delta = (end_log - start_log) / threshold
    pos_mask = delta >= 0
    neg_mask = ~pos_mask
    events = torch.zeros_like(delta)
    events[pos_mask] = torch.floor(delta[pos_mask])
    events[neg_mask] = torch.ceil(delta[neg_mask])
    return events.squeeze(1)


def compute_event_loss(
    rendered_frames: torch.Tensor,
    gt_events: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    start_log = rendered_frames[:-1]
    end_log = rendered_frames[1:]
    estimated = _estimate_event_bins((start_log, end_log), threshold)
    estimated_flat = estimated.view(estimated.shape[0], -1)
    gt_flat = gt_events.view(estimated.shape[0], -1).to(estimated_flat.device)
    return torch.mean((estimated_flat - gt_flat) ** 2)