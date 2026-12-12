from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import AutoModel


@dataclass
class HybridStudentOutput:
    loss: torch.Tensor | None
    task_a_logits: torch.Tensor | None
    task_c_logits: torch.Tensor | None
    task_c_ranking_scores: torch.Tensor | None
    routing_logits: torch.Tensor | None
    pooled_output: torch.Tensor
    semantic_projection: torch.Tensor


class HybridStudentModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        *,
        num_labels: int = 2,
        enable_task_a: bool = True,
        enable_task_c: bool = True,
        enable_task_c_ranking: bool = False,
        enable_routing_head: bool = False,
        routing_num_experts: int = 3,
        routing_loss_weight: float = 0.0,
        ranking_loss_weight: float = 0.0,
        semantic_projection_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        dropout_prob = getattr(self.encoder.config, "hidden_dropout_prob", 0.1)
        self.dropout = nn.Dropout(dropout_prob)
        self.semantic_projection = nn.Linear(hidden_size, semantic_projection_dim)

        self.enable_task_a = enable_task_a
        self.enable_task_c = enable_task_c
        self.enable_task_c_ranking = enable_task_c_ranking
        self.enable_routing_head = enable_routing_head
        self.routing_loss_weight = routing_loss_weight
        self.ranking_loss_weight = ranking_loss_weight

        self.task_a_head = nn.Linear(hidden_size, num_labels) if enable_task_a else None
        self.task_c_head = nn.Linear(hidden_size, num_labels) if enable_task_c else None
        self.task_c_ranking_head = nn.Linear(hidden_size, 1) if enable_task_c_ranking else None
        self.routing_head = nn.Linear(hidden_size, routing_num_experts) if enable_routing_head else None

    def _pool(self, outputs: Any, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        last_hidden = outputs.last_hidden_state
        if attention_mask is None:
            return last_hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        ranking_labels: torch.Tensor | None = None,
        routing_targets: torch.Tensor | None = None,
    ) -> HybridStudentOutput:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = self.dropout(self._pool(outputs, attention_mask))
        semantic_projection = nn.functional.normalize(self.semantic_projection(pooled), p=2, dim=-1)

        task_a_logits = self.task_a_head(pooled) if self.task_a_head is not None else None
        task_c_logits = self.task_c_head(pooled) if self.task_c_head is not None else None
        task_c_ranking_scores = self.task_c_ranking_head(pooled).squeeze(-1) if self.task_c_ranking_head is not None else None
        routing_logits = self.routing_head(pooled) if self.routing_head is not None else None

        total_loss = None
        if labels is not None and task_ids is not None:
            if self.enable_task_a and task_a_logits is not None:
                task_a_mask = task_ids == 0
                if torch.any(task_a_mask):
                    task_a_loss = nn.functional.cross_entropy(task_a_logits[task_a_mask], labels[task_a_mask])
                    total_loss = task_a_loss if total_loss is None else total_loss + task_a_loss
            if self.enable_task_c and task_c_logits is not None:
                task_c_mask = task_ids == 1
                if torch.any(task_c_mask):
                    task_c_loss = nn.functional.cross_entropy(task_c_logits[task_c_mask], labels[task_c_mask])
                    total_loss = task_c_loss if total_loss is None else total_loss + task_c_loss
                    if self.enable_task_c_ranking and task_c_ranking_scores is not None and ranking_labels is not None:
                        rank_loss = nn.functional.binary_cross_entropy_with_logits(
                            task_c_ranking_scores[task_c_mask],
                            ranking_labels[task_c_mask].float(),
                        )
                        weighted_rank_loss = self.ranking_loss_weight * rank_loss
                        total_loss = weighted_rank_loss if total_loss is None else total_loss + weighted_rank_loss

        if self.enable_routing_head and routing_logits is not None and routing_targets is not None:
            routing_log_probs = torch.log_softmax(routing_logits, dim=-1)
            routing_loss = -(routing_targets * routing_log_probs).sum(dim=-1).mean()
            weighted_routing_loss = self.routing_loss_weight * routing_loss
            total_loss = weighted_routing_loss if total_loss is None else total_loss + weighted_routing_loss

        return HybridStudentOutput(
            loss=total_loss,
            task_a_logits=task_a_logits,
            task_c_logits=task_c_logits,
            task_c_ranking_scores=task_c_ranking_scores,
            routing_logits=routing_logits,
            pooled_output=pooled,
            semantic_projection=semantic_projection,
        )
