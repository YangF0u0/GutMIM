"""Sequence-only non-causal backbone with an explicit internal PAD boundary."""
from __future__ import annotations

import importlib
import inspect
import math
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange, repeat


def _masked(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return value * mask.unsqueeze(-1).to(value.dtype)


def _masked_softmax_kernel(performer_impl, data: torch.Tensor, projection_matrix: torch.Tensor, *, is_query: bool, valid_keys: torch.Tensor | None) -> torch.Tensor:
    normalizer = data.shape[-1] ** -0.25
    ratio = projection_matrix.shape[0] ** -0.5
    projection = repeat(projection_matrix, "j d -> b h j d", b=data.shape[0], h=data.shape[1]).type_as(data)
    data_dash = torch.einsum("...id,...jd->...ij", normalizer * data, projection)
    diag_data = (data.square().sum(dim=-1) / 2.0) * (normalizer ** 2)
    diag_data = diag_data.unsqueeze(-1)
    if is_query:
        stabilizer = torch.amax(data_dash, dim=-1, keepdim=True).detach()
    else:
        if valid_keys is None:
            raise ValueError("valid_keys is required for masked key projection")
        valid = valid_keys[:, None, :, None]
        masked_dash = data_dash.masked_fill(~valid, float("-inf"))
        stabilizer = torch.amax(masked_dash, dim=(-1, -2), keepdim=True)
        has_valid = valid_keys.any(dim=-1).view(-1, 1, 1, 1)
        stabilizer = torch.where(has_valid, stabilizer, torch.zeros_like(stabilizer)).detach()
    features = ratio * (torch.exp(data_dash - diag_data - stabilizer) + 1e-4)
    if not is_query:
        features = features.masked_fill(~valid_keys[:, None, :, None], 0.0)
    return features.type_as(data)


def _safe_fast_attention(fast_attention: nn.Module, performer_impl: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor | None) -> torch.Tensor:
    device = q.device
    if fast_attention.no_projection:
        q_features = q.softmax(dim=-1)
        key_logits = torch.exp(k) if fast_attention.causal else k
        if not fast_attention.causal:
            if key_mask is not None:
                key_logits = key_logits.masked_fill(~key_mask[:, None, :, None], float("-inf"))
            k_features = key_logits.softmax(dim=-2)
            if key_mask is not None:
                k_features = k_features.masked_fill(~key_mask[:, None, :, None], 0.0)
        else:
            k_features = key_logits
            if key_mask is not None:
                k_features = k_features.masked_fill(~key_mask[:, None, :, None], 0.0)
    elif fast_attention.generalized_attention:
        create_kernel = lambda value: performer_impl.generalized_kernel(value, kernel_fn=fast_attention.kernel_fn, projection_matrix=fast_attention.projection_matrix, device=device)
        q_features, k_features = create_kernel(q), create_kernel(k)
        if key_mask is not None:
            k_features = k_features.masked_fill(~key_mask[:, None, :, None], 0.0)
    else:
        q_features = _masked_softmax_kernel(performer_impl, q, fast_attention.projection_matrix, is_query=True, valid_keys=None)
        k_features = _masked_softmax_kernel(performer_impl, k, fast_attention.projection_matrix, is_query=False, valid_keys=key_mask)
    if key_mask is not None:
        v = v.masked_fill(~key_mask[:, None, :, None], 0.0)
    attention = performer_impl.linear_attention if not fast_attention.causal else fast_attention.causal_linear_fn
    return attention(q_features, k_features, v)


def _safe_performer_attention_forward(self, x, pos_emb=None, context=None, mask=None, context_mask=None, **kwargs):
    """Performer attention with PAD keys removed before feature statistics and sums."""
    performer_impl = importlib.import_module("performer_pytorch.performer_pytorch")
    b, n, _, h, gh = *x.shape, self.heads, self.global_heads
    cross_attend = context is not None
    context = x if context is None else context
    if context_mask is None and not cross_attend:
        context_mask = mask
    q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)
    q, k, v = (rearrange(value, "b n (h d) -> b h n d", h=h) for value in (q, k, v))
    q, lq = q[:, :gh], q[:, gh:]
    k, lk = k[:, :gh], k[:, gh:]
    v, lv = v[:, :gh], v[:, gh:]
    attention_outputs = []
    if q.numel() > 0:
        if pos_emb is not None and not cross_attend:
            q, k = performer_impl.apply_rotary_pos_emb(q, k, pos_emb)
        attention_outputs.append(_safe_fast_attention(self.fast_attention, performer_impl, q, k, v, context_mask))
    if lq.numel() > 0:
        if cross_attend:
            raise AssertionError("local attention is not compatible with cross attention")
        attention_outputs.append(self.local_attn(lq, lk, lv, input_mask=mask))
    output = torch.cat(attention_outputs, dim=1)
    output = rearrange(output, "b h n d -> b n (h d)")
    return self.dropout(self.to_out(output))


def _patch_performer_attention() -> None:
    performer_impl = importlib.import_module("performer_pytorch.performer_pytorch")
    attention = performer_impl.Attention
    if not getattr(attention, "_guttum_safe_forward", False):
        attention.forward = _safe_performer_attention_forward
        attention._guttum_safe_forward = True


class PerformerBackbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        try:
            module = importlib.import_module("performer_pytorch")
            _patch_performer_attention()
            performer = module.Performer
        except (ImportError, AttributeError) as exc:
            raise ImportError("backbone='performer' requires performer-pytorch") from exc
        kwargs = {"dim": cfg.d_model, "depth": cfg.num_layers, "heads": cfg.num_heads, "dim_head": cfg.d_model // cfg.num_heads, "causal": False, "ff_mult": max(1, math.ceil(cfg.intermediate_size / cfg.d_model)), "attn_dropout": cfg.dropout, "ff_dropout": cfg.dropout, "feature_redraw_interval": None, "auto_check_redraw": False, "qkv_bias": True}
        try:
            signature = inspect.signature(performer)
            if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
                kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
        except (TypeError, ValueError):
            pass
        self.encoder = performer(**kwargs)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, fusion_output: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mask = fusion_output["attention_mask"].bool()
        hidden = self.encoder(fusion_output["token_emb"], mask=mask)
        if not isinstance(hidden, torch.Tensor):
            hidden = getattr(hidden, "last_hidden_state", hidden[0] if isinstance(hidden, (tuple, list)) else hidden)
        if not isinstance(hidden, torch.Tensor):
            raise TypeError("Performer must return a tensor hidden state")
        return {"hidden_states": _masked(self.norm(hidden), mask), "input_mask": mask}


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.impl = PerformerBackbone(cfg)

    def forward(self, fusion_output: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.impl(fusion_output)
