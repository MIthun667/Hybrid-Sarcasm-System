from __future__ import annotations

import torch
from torch import nn


def masked_cross_entropy_loss(logits: torch.Tensor | None, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if logits is None or not torch.any(mask):
        return torch.zeros((), device=labels.device)
    return nn.functional.cross_entropy(logits[mask], labels[mask])


def temperature_scaled_kd_loss(
    student_logits: torch.Tensor | None,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if student_logits is None or not torch.any(mask):
        return torch.zeros((), device=teacher_logits.device)
    student = student_logits[mask] / temperature
    teacher = teacher_logits[mask] / temperature
    teacher_probs = torch.softmax(teacher, dim=-1)
    student_log_probs = torch.log_softmax(student, dim=-1)
    return nn.functional.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)


def task_c_margin_ranking_loss(
    ranking_scores: torch.Tensor | None,
    labels: torch.Tensor,
    mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if ranking_scores is None or not torch.any(mask):
        return torch.zeros((), device=labels.device)
    scores = ranking_scores[mask]
    targets = (labels[mask].float() * 2.0) - 1.0
    zeros = torch.zeros_like(scores)
    return nn.functional.margin_ranking_loss(scores, zeros, targets, margin=margin)


def router_imitation_kl_loss(
    student_routing_logits: torch.Tensor | None,
    router_targets: torch.Tensor | None,
) -> torch.Tensor:
    if student_routing_logits is None or router_targets is None:
        device = student_routing_logits.device if student_routing_logits is not None else "cpu"
        return torch.zeros((), device=device)
    return nn.functional.kl_div(
        torch.log_softmax(student_routing_logits, dim=-1),
        router_targets,
        reduction="batchmean",
    )


def semantic_alignment_loss(
    semantic_projection: torch.Tensor,
    reference_projection: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if not torch.any(valid_mask):
        return torch.zeros((), device=semantic_projection.device)
    student = semantic_projection[valid_mask]
    reference = reference_projection[valid_mask]
    cosine = nn.functional.cosine_similarity(student, reference, dim=-1)
    return (1.0 - cosine).mean()
