from __future__ import annotations

import importlib
from types import MethodType
from typing import Any

import torch
from einops import rearrange

from gutmim.backbone import _masked_softmax_kernel, _safe_performer_attention_forward


class PerformerAttentionCollector:
    """Temporarily capture the effective Performer attention of this model instance."""

    def __init__(self, model: torch.nn.Module, *, layers=None):
        self.model = model
        self.layers = layers
        self.layer_names = ()
        self.matrices: list[tuple[str, torch.Tensor]] = []
        self._restore: list[tuple[torch.nn.Module, bool, Any]] = []

    @staticmethod
    def _features(attention: torch.nn.Module, performer_impl: Any, q: torch.Tensor,
                  k: torch.Tensor, key_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        fast = attention.fast_attention
        if fast.causal:
            raise ValueError("candidate extraction requires the registered non-causal Performer")
        if fast.no_projection:
            q_features = q.softmax(dim=-1)
            key_logits = k
            if key_mask is not None:
                key_logits = key_logits.masked_fill(~key_mask[:, None, :, None], float("-inf"))
            k_features = key_logits.softmax(dim=-2)
            if key_mask is not None:
                k_features = k_features.masked_fill(~key_mask[:, None, :, None], 0.0)
        elif fast.generalized_attention:
            q_features = performer_impl.generalized_kernel(
                q, kernel_fn=fast.kernel_fn, projection_matrix=fast.projection_matrix, device=q.device
            )
            k_features = performer_impl.generalized_kernel(
                k, kernel_fn=fast.kernel_fn, projection_matrix=fast.projection_matrix, device=k.device
            )
            if key_mask is not None:
                k_features = k_features.masked_fill(~key_mask[:, None, :, None], 0.0)
        else:
            q_features = _masked_softmax_kernel(
                performer_impl, q, fast.projection_matrix, is_query=True, valid_keys=None
            )
            k_features = _masked_softmax_kernel(
                performer_impl, k, fast.projection_matrix, is_query=False, valid_keys=key_mask
            )
        return q_features, k_features

    @classmethod
    def _effective_matrix(cls, attention: torch.nn.Module, x: torch.Tensor,
                          pos_emb: torch.Tensor | None, context: torch.Tensor | None,
                          mask: torch.Tensor | None, context_mask: torch.Tensor | None) -> torch.Tensor:
        if context is not None:
            raise ValueError("registered GutMIM Performer layers must use self-attention")
        performer_impl = importlib.import_module("performer_pytorch.performer_pytorch")
        b, _, _, heads, global_heads = *x.shape, attention.heads, attention.global_heads
        context = x
        if context_mask is None:
            context_mask = mask
        q = attention.to_q(x)
        k = attention.to_k(context)
        q, k = (rearrange(value, "b n (h d) -> b h n d", h=heads) for value in (q, k))
        q = q[:, :global_heads]
        k = k[:, :global_heads]
        if heads != global_heads:
            raise ValueError("local attention heads are not part of the registered Performer contract")
        if pos_emb is not None:
            q, k = performer_impl.apply_rotary_pos_emb(q, k, pos_emb)
        key_mask = context_mask.bool() if context_mask is not None else None
        q_features, k_features = cls._features(attention, performer_impl, q, k, key_mask)
        affinity = torch.einsum("bhqd,bhkd->bhqk", q_features, k_features)
        denominator = affinity.sum(dim=-1, keepdim=True)
        matrix = affinity / denominator.clamp_min(torch.finfo(affinity.dtype).tiny)
        matrix = torch.where(denominator > 0, matrix, torch.zeros_like(matrix))
        if key_mask is not None:
            matrix = matrix.masked_fill(~key_mask[:, None, None, :], 0.0)
        return matrix

    def __enter__(self) -> "PerformerAttentionCollector":
        modules = [
            (name, module) for name, module in self.model.named_modules()
            if all(hasattr(module, item) for item in ("fast_attention", "to_q", "to_k", "heads", "global_heads"))
        ]
        if not modules:
            raise RuntimeError("no registered Performer attention instances were found")
        if self.layers is not None:
            if not isinstance(self.layers, (list, tuple)) or not self.layers:
                raise ValueError("layers must be a nonempty list of integer indices")
            selected = []
            for index in self.layers:
                if isinstance(index, bool) or not isinstance(index, int) or not -len(modules) <= index < len(modules):
                    raise ValueError("attention layer index is outside the model")
                actual = index % len(modules)
                if actual in selected:
                    raise ValueError("attention layer indices must be unique")
                selected.append(actual)
            modules = [modules[index] for index in selected]
        self.layer_names = tuple(name for name, _module in modules)
        for index, (name, module) in enumerate(modules):
            had_instance_forward = "forward" in module.__dict__
            old_instance_forward = module.__dict__.get("forward")
            self._restore.append((module, had_instance_forward, old_instance_forward))

            def capture(instance, x, pos_emb=None, context=None, mask=None,
                        context_mask=None, _name=name, **kwargs):
                matrix = self._effective_matrix(instance, x, pos_emb, context, mask, context_mask)
                self.matrices.append((_name, matrix.detach()))
                return _safe_performer_attention_forward(
                    instance, x, pos_emb=pos_emb, context=context, mask=mask,
                    context_mask=context_mask, **kwargs
                )

            module.forward = MethodType(capture, module)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        for module, had_instance_forward, old_instance_forward in reversed(self._restore):
            if had_instance_forward:
                module.forward = old_instance_forward
            else:
                delattr(module, "forward")
        self._restore.clear()


@torch.no_grad()
def member_importance(matrices: list[tuple[str, torch.Tensor]],
                      input_mask: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    valid = input_mask.bool() & token_ids.ne(0)
    if not matrices:
        raise ValueError("attention collection is empty")
    total = None
    for _, attention in matrices:
        if attention.shape[0] != valid.shape[0] or attention.shape[2:] != (valid.shape[1], valid.shape[1]):
            raise ValueError("captured Performer attention and token axes differ")
        query_mass = (attention * valid[:, None, :, None].to(attention.dtype)).sum(dim=2).mean(dim=1)
        total = query_mass if total is None else total + query_mass
    mass = total / len(matrices)
    mass = mass * valid.to(mass.dtype)
    denominator = mass.sum(dim=1, keepdim=True)
    if torch.any(denominator <= 0):
        raise ValueError("each sample must have at least one valid microbial token")
    scores = mass / denominator
    if not torch.allclose(scores.sum(dim=1), torch.ones(scores.shape[0], device=scores.device, dtype=scores.dtype), atol=1e-5, rtol=1e-5):
        raise AssertionError("member importance K is not normalized")
    return scores
