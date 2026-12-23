#!/usr/bin/env python3
"""Local torch 2.6 compatibility shim for installed xfuser 0.8.0.

The installed xfuser uses newer torch.library features at import time
(PEP585 return annotations in custom_op and custom_op(tags=...)). We patch
only the in-process decorators before xfuser is imported; no site-packages
files are modified and no files are written by this module.
"""
from __future__ import annotations

import typing

_APPLIED = False
_INFO = {}


def apply():
    """Patch torch.library for xfuser 0.8.0 import compatibility. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return dict(_INFO)
    import torch
    import torch.library as tl

    orig_infer_schema = tl.infer_schema

    def infer_schema_compat(func, *args, **kwargs):
        ann = getattr(func, "__annotations__", None)
        if ann:
            changed = False
            new_ann = dict(ann)
            for key, value in ann.items():
                if typing.get_origin(value) is list:
                    args_t = typing.get_args(value)
                    new_ann[key] = typing.List[args_t[0]] if args_t else typing.List
                    changed = True
            if changed:
                try:
                    func.__annotations__ = new_ann
                except Exception:
                    pass
        return orig_infer_schema(func, *args, **kwargs)

    tl.infer_schema = infer_schema_compat
    # torch._library.custom_ops imports infer_schema by name at import time.
    try:
        import torch._library.custom_ops as co
        if hasattr(co, "infer_schema"):
            co.infer_schema = infer_schema_compat
    except Exception:
        pass

    orig_custom_op = tl.custom_op

    def custom_op_compat(name, fn=None, /, **kwargs):
        # torch 2.6 custom_op has no tags= keyword; tags only affect compile/cudagraph.
        kwargs.pop("tags", None)
        return orig_custom_op(name, fn, **kwargs)

    tl.custom_op = custom_op_compat
    try:
        import torch._library.custom_ops as co
        co.custom_op = custom_op_compat
    except Exception:
        pass

    _APPLIED = True
    _INFO.update({
        "applied": True,
        "torch": torch.__version__,
        "patch_infer_schema": "builtin list[...] return annotations -> typing.List[...]",
        "patch_custom_op": "drop unsupported tags= keyword",
        "site_packages_modified": False,
    })
    return dict(_INFO)


def info():
    return dict(_INFO)


_RING_SAGE_PATCHED = False


def patch_ring_sage_attention():
    """Adapt xfuser's SAGE_AUTO fwd-only adapter to SageAttention 1.0.6.

    xfuser 0.8.0 expects sageattn(..., return_lse=True) -> (out, lse), while
    the locally installed SageAttention 1.0.6 sageattn() ignores return_lse and
    returns a single tensor. In this task xfuser ring degree is 1 (ulysses=2),
    so the returned softmax LSE is not consumed for online-softmax accumulation;
    a shape-compatible zero LSE is sufficient for the forward-only inference
    path. This shim never changes the attention output tensor.
    """
    global _RING_SAGE_PATCHED
    if _RING_SAGE_PATCHED:
        return dict(_INFO)
    import torch
    from yunchang.kernels import AttnType
    import xfuser.core.long_ctx_attention.ring.ring_flash_attn as rfa

    orig_select = rfa.select_flash_attn_impl

    def select_compat(impl_type, stage="fwd-bwd", attn_processor=None):
        fn = orig_select(impl_type, stage, attn_processor)
        if impl_type == AttnType.SAGE_AUTO and stage == "fwd-only":
            def wrapped(q, k, v, *args, **kwargs):
                out = fn(q, k, v, *args, **kwargs)
                if isinstance(out, tuple):
                    return out
                lse = torch.zeros(
                    int(q.shape[0]), int(q.shape[2]), int(q.shape[1]),
                    device=q.device, dtype=torch.float32)
                return out, lse
            return wrapped
        return fn

    rfa.select_flash_attn_impl = select_compat
    _RING_SAGE_PATCHED = True
    _INFO.update({
        "ring_sage_patch": True,
        "ring_sage_note": "SageAttention 1.0.6 returns a single tensor; xfuser ring=1 consumes only out",
    })
    return dict(_INFO)
