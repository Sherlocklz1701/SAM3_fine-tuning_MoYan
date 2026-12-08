#!/usr/bin/env python3
"""LoRA for SAM3 image model (SAM3FT-001 round 3, task-1).

Frozen design (runs/SAM3FT-001/lora/spec/experiment_spec.md §4):
  - LoRALinear wraps nn.Linear (base weight/bias frozen, new lora_A/lora_B, scaling=alpha/r).
  - LoraMultiheadAttention wraps both MHA forms present in SAM3:
      * sam3.model.model_misc.MultiheadAttention (== MultiheadAttentionWrapper, batch_first=True)
      * torch.nn.MultiheadAttention (decoder self_attn / ca_text, batch_first=False)
    LoRA is applied on the combined in-proj (QKV) and out-proj; forward computes
    Q/K/V with effective (base+LoRA) weights then delegates to the underlying
    attention functional.
  - apply_lora(model, rank, alpha): recursively wraps target prefixes
    (backbone.vision_backbone.trunk.* / transformer.encoder.* / transformer.decoder.*),
    then freezes ALL non-LoRA parameters (only LoRA params trainable).

Optimizer integration: lora_param_modifier -> sam3/train/optim/optimizer.py pulls params
whose name contains '.lora_A'/'.lora_B' into a dedicated param group with base_lr (≈2e-4).
The modifier must run BEFORE layer_decay_param_modifier so layer decay never sees LoRA names.
"""
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- targets
TARGET_PREFIXES = (
    "backbone.vision_backbone.trunk",
    "transformer.encoder",
    "transformer.decoder",
)

_CUSTOM_MHA_CLS = None
_CUSTOM_MHA_FWD = None


def _custom_mha():
    global _CUSTOM_MHA_CLS, _CUSTOM_MHA_FWD
    if _CUSTOM_MHA_CLS is None:
        from sam3.model.model_misc import (
            MultiheadAttention as _C,
            multi_head_attention_forward as _F,
        )

        _CUSTOM_MHA_CLS, _CUSTOM_MHA_FWD = _C, _F
    return _CUSTOM_MHA_CLS, _CUSTOM_MHA_FWD


def _is_custom_mha(mod):
    try:
        cls, _ = _custom_mha()
        return isinstance(mod, cls)
    except Exception:
        return False


# --------------------------------------------------------------------------- LoRALinear
class LoRALinear(nn.Module):
    """Wrap an nn.Linear: base weights frozen, low-rank LoRA path (scaling = alpha / r)."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        assert isinstance(linear, nn.Linear), type(linear)
        self.weight = linear.weight  # same Parameter object (frozen after apply_lora)
        self.bias = linear.bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        w = linear.weight
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=w.device, dtype=w.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.empty(self.out_features, self.rank, device=w.device, dtype=w.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base + self.scaling * delta


# --------------------------------------------------------------------------- MHA wrapper
class LoraMultiheadAttention(nn.Module):
    """Wrap a MultiheadAttention (custom model_misc or torch), adding LoRA on in-proj & out-proj."""

    def __init__(self, mha: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.inner = mha
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        embed = mha.embed_dim
        # mirror common attrs so downstream attribute reads still work on the wrapper
        self.embed_dim = embed
        self.num_heads = mha.num_heads
        self.batch_first = getattr(mha, "batch_first", False)
        self.kdim = getattr(mha, "kdim", embed)
        self.vdim = getattr(mha, "vdim", embed)
        self._qkv_same_embed_dim = getattr(mha, "_qkv_same_embed_dim", True)

        inw = getattr(mha, "in_proj_weight", None)
        if inw is None:
            raise NotImplementedError(
                "LoRA MHA wrapper only supports combined in_proj_weight (qkv same embed dim)"
            )
        self.lora_A_in = nn.Parameter(
            torch.empty(self.rank, embed, device=inw.device, dtype=inw.dtype)
        )
        self.lora_B_in = nn.Parameter(
            torch.empty(3 * embed, self.rank, device=inw.device, dtype=inw.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A_in, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_in)

        outw = mha.out_proj.weight
        self.lora_A_out = nn.Parameter(
            torch.empty(self.rank, embed, device=outw.device, dtype=outw.dtype)
        )
        self.lora_B_out = nn.Parameter(
            torch.empty(embed, self.rank, device=outw.device, dtype=outw.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A_out, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_out)

    # ---- effective (base + LoRA) projection weights, grad flows to LoRA params ----
    def _eff_in_proj_weight(self):
        return self.inner.in_proj_weight + self.scaling * (
            self.lora_B_in @ self.lora_A_in
        )

    def _eff_out_proj_weight(self):
        return self.inner.out_proj.weight + self.scaling * (
            self.lora_B_out @ self.lora_A_out
        )

    # unified entry: accepts BOTH call conventions used in SAM3
    def forward(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask=None,
        need_weights=None,
        attn_mask=None,
        average_attn_weights=True,
        attn_bias=None,
        is_causal=False,
    ):
        if key is None:
            key = query
        if value is None:
            value = key
        if _is_custom_mha(self.inner):
            if need_weights is None:
                need_weights = False
            return self._forward_custom(
                query, key, value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                attn_bias=attn_bias,
            )
        # torch nn.MultiheadAttention
        if need_weights is None:
            need_weights = True
        return self._forward_torch(
            query, key, value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

    def _forward_custom(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=False,
        attn_mask=None,
        average_attn_weights=True,
        attn_bias=None,
    ):
        from sam3.model.model_misc import multi_head_attention_forward as mhaf

        inner = self.inner
        is_batched = query.dim() == 3
        if key_padding_mask is not None:
            _kpm_dtype = key_padding_mask.dtype
            if _kpm_dtype != torch.bool and not torch.is_floating_point(key_padding_mask):
                raise AssertionError(
                    "only bool and floating types of key_padding_mask are supported"
                )
        if getattr(inner, "batch_first", False) and is_batched:
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = [x.transpose(1, 0) for x in (query, key)]
                    value = key
            else:
                query, key, value = [x.transpose(1, 0) for x in (query, key, value)]
        if not getattr(inner, "_qkv_same_embed_dim", True):
            raise NotImplementedError("custom MHA with separate proj weights not supported")
        attn_output, attn_output_weights = mhaf(
            query,
            key,
            value,
            inner.embed_dim,
            inner.num_heads,
            self._eff_in_proj_weight(),
            inner.in_proj_bias,
            inner.bias_k,
            inner.bias_v,
            inner.add_zero_attn,
            inner.dropout,
            self._eff_out_proj_weight(),
            inner.out_proj.bias,
            training=inner.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            attn_type=inner.attn_type,
            attn_sparsity=inner.sparsity,
            attn_bias=attn_bias,
            use_fa3=getattr(inner, "use_fa3", False),
        )
        if getattr(inner, "batch_first", False) and is_batched:
            return attn_output.transpose(1, 0), attn_output_weights
        return attn_output, attn_output_weights

    def _forward_torch(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        inner = self.inner
        is_batched = query.dim() == 3
        if getattr(inner, "batch_first", False) and is_batched:
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = (x.transpose(1, 0) for x in (query, key))
                    value = key
            else:
                query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        eff_in = self._eff_in_proj_weight()
        d = inner.embed_dim
        eff_q = eff_in[:d]
        eff_k = eff_in[d : 2 * d]
        eff_v = eff_in[2 * d :]

        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query.dtype,
        )
        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        attn_output, attn_output_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            inner.embed_dim,
            inner.num_heads,
            inner.in_proj_weight,
            inner.in_proj_bias,
            inner.bias_k,
            inner.bias_v,
            inner.add_zero_attn,
            inner.dropout,
            self._eff_out_proj_weight(),
            inner.out_proj.bias,
            training=inner.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            use_separate_proj_weight=True,
            q_proj_weight=eff_q,
            k_proj_weight=eff_k,
            v_proj_weight=eff_v,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
        if getattr(inner, "batch_first", False) and is_batched:
            return attn_output.transpose(1, 0), attn_output_weights
        return attn_output, attn_output_weights


# --------------------------------------------------------------------------- apply
def _path_in_target(path):
    return path.startswith(TARGET_PREFIXES)


def apply_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> dict:
    """Replace target linears/MHAs with LoRA wrappers, then freeze all non-LoRA params."""
    replaced_linear = 0
    replaced_mha = 0

    def rec(mod, path):
        nonlocal replaced_linear, replaced_mha
        if not _path_in_target(path):
            for name, child in list(mod._modules.items()):
                if child is not None:
                    rec(child, f"{path}.{name}" if path else name)
            return mod
        if isinstance(mod, nn.MultiheadAttention) or _is_custom_mha(mod):
            replaced_mha += 1
            return LoraMultiheadAttention(mod, rank, alpha)
        if isinstance(mod, nn.Linear):
            replaced_linear += 1
            return LoRALinear(mod, rank, alpha)
        for name, child in list(mod._modules.items()):
            if child is not None:
                child_path = f"{path}.{name}" if path else name
                mod._modules[name] = rec(child, child_path)
        return mod

    for name, child in list(model._modules.items()):
        model._modules[name] = rec(child, name)

    n_trainable = 0
    n_total = 0
    for pname, p in model.named_parameters():
        n_total += p.numel()
        is_lora = (".lora_A" in pname) or (".lora_B" in pname)
        if is_lora:
            p.requires_grad_(True)
            n_trainable += p.numel()
        else:
            p.requires_grad_(False)

    # assert only LoRA params are trainable
    bad = [n for n, p in model.named_parameters() if p.requires_grad and
           not (".lora_A" in n or ".lora_B" in n)]
    assert not bad, f"non-LoRA params still trainable: {bad[:5]}"
    assert n_trainable > 0, "no trainable LoRA parameters"

    info = {
        "rank": rank,
        "alpha": alpha,
        "scaling": alpha / rank,
        "replaced_linears": replaced_linear,
        "replaced_mha": replaced_mha,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "trainable_ratio": n_trainable / max(n_total, 1),
    }
    logger.info("LoRA applied: %s", info)
    print(
        f"[sam3_lora] rank={rank} alpha={alpha} scaling={alpha / rank:.4f} | "
        f"replaced_linears={replaced_linear} replaced_mha={replaced_mha} | "
        f"trainable={n_trainable} total={n_total} ({n_trainable / max(n_total, 1) * 100:.3f}%)"
    )
    if replaced_linear == 0 and replaced_mha == 0:
        raise RuntimeError("apply_lora: replaced 0 modules, check target prefixes")
    return info


# --------------------------------------------------------------------------- export helpers
def build_merged_state_dict(model: nn.Module) -> dict:
    """Fold LoRA deltas into the base weights, return a state dict with ORIGINAL
    (standard, non-wrapped) key names = exactly a fresh build_sam3_image_model state dict."""
    out = {}
    for pname, p in model.state_dict().items():
        leaf = pname.rsplit(".", 1)[-1]
        if leaf.startswith("lora_A") or leaf.startswith("lora_B"):  # LoRA-only params
            continue
        if ".inner." in pname:  # MHA params now held under .inner.*
            continue
        out[pname] = p.clone()

    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            w = mod.weight.detach() + mod.scaling * (
                mod.lora_B.detach() @ mod.lora_A.detach()
            )
            out[f"{name}.weight"] = w.clone()
            if mod.bias is not None:
                out[f"{name}.bias"] = mod.bias.detach().clone()
        elif isinstance(mod, LoraMultiheadAttention):
            inner = mod.inner
            eff_in = inner.in_proj_weight.detach() + mod.scaling * (
                mod.lora_B_in.detach() @ mod.lora_A_in.detach()
            )
            eff_out = inner.out_proj.weight.detach() + mod.scaling * (
                mod.lora_B_out.detach() @ mod.lora_A_out.detach()
            )
            out[f"{name}.in_proj_weight"] = eff_in.clone()
            if inner.in_proj_bias is not None:
                out[f"{name}.in_proj_bias"] = inner.in_proj_bias.detach().clone()
            out[f"{name}.out_proj.weight"] = eff_out.clone()
            if inner.out_proj.bias is not None:
                out[f"{name}.out_proj.bias"] = inner.out_proj.bias.detach().clone()
            for extra in ("bias_k", "bias_v"):
                v = getattr(inner, extra, None)
                if v is not None:
                    out[f"{name}.{extra}"] = v.detach().clone()
                else:
                    out.pop(f"{name}.{extra}", None)

    return {k: v for k, v in out.items() if v is not None}


def extract_lora_adapter(model: nn.Module) -> dict:
    """Return a lightweight LoRA adapter dict: only lora_A/lora_B params + meta."""
    A, B = {}, {}
    rank = alpha = scaling = None
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            A[f"{name}.lora_A"] = mod.lora_A.detach().clone()
            B[f"{name}.lora_B"] = mod.lora_B.detach().clone()
            rank, alpha, scaling = mod.rank, mod.alpha, mod.scaling
        elif isinstance(mod, LoraMultiheadAttention):
            A[f"{name}.lora_A_in"] = mod.lora_A_in.detach().clone()
            B[f"{name}.lora_B_in"] = mod.lora_B_in.detach().clone()
            A[f"{name}.lora_A_out"] = mod.lora_A_out.detach().clone()
            B[f"{name}.lora_B_out"] = mod.lora_B_out.detach().clone()
            rank, alpha, scaling = mod.rank, mod.alpha, mod.scaling
    return {
        "schema_version": "1.0",
        "type": "sam3_lora_adapter",
        "rank": rank,
        "alpha": alpha,
        "scaling": scaling,
        "n_lora_modules": len(A),
        "lora_A": A,
        "lora_B": B,
    }
