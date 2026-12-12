"""Qwen3-VL text prefill SDPA optimization excerpt for a compatible GPU runtime.

This module imports no accelerator libraries. It is independent of LocalVLM.
The portfolio tests exercise it exclusively through fake tensor and kernel objects.
"""

from contextlib import contextmanager


def _last_contiguous(tensor):
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _layout(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "offset": tensor.storage_offset(), "dtype": str(tensor.dtype)}


def _prefill(torch, repeat_kv, module, query, key, value, attention_mask, dropout=0.0,
             scaling=None, is_causal=None, *, stats=None, **kwargs):
    n = query.shape[2]
    if (
        not 1 < n <= 4800 or tuple(query.shape) != (1, 32, n, 128)
        or tuple(key.shape) != (1, 8, n, 128) or key.shape != value.shape
        or not query.is_cuda
        or any(t.device != query.device or t.dtype != torch.float16 for t in (query, key, value))
        or dropout != 0.0 or module.num_key_value_groups != 4
        or scaling != 128 ** -0.5 or kwargs.get("output_attentions", False)
        or kwargs.get("head_mask") is not None
    ):
        raise ValueError("SDPA_TEXT_PREFILL_CONTRACT")
    if attention_mask is not None:
        if (attention_mask.ndim != 4 or attention_mask.device != query.device
                or attention_mask.dtype not in (torch.bool, torch.float16, torch.float32)
                or attention_mask.shape[0] != 1 or attention_mask.shape[1] not in (1, 32)
                or attention_mask.shape[2] not in (1, n) or attention_mask.shape[3] < n):
            raise ValueError("SDPA_TEXT_PREFILL_MASK")
        attention_mask = _last_contiguous(attention_mask[:, :, :, :n])
    if is_causal is None:
        is_causal = attention_mask is None and module.is_causal
    query = _last_contiguous(query)
    key = _last_contiguous(repeat_kv(key, 4))
    value = _last_contiguous(repeat_kv(value, 4))
    if stats is not None:
        stats["prefill_intercepted"] += 1
        stats["mask_present_calls"] += int(attention_mask is not None)
        if len(stats["samples"]) < 6:
            stats["samples"].append({"device": str(query.device), "q": _layout(query),
                                     "k": _layout(key), "v": _layout(value),
                                     "mask": None if attention_mask is None else _layout(attention_mask),
                                     "is_causal": is_causal})
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        result = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=dropout,
            is_causal=is_causal, scale=scaling, enable_gqa=False,
        )
    return result.transpose(1, 2).contiguous(), None


@contextmanager
def decoder_prefill_guard(model, *, torch, repeat_kv, interface, modeling):
    """Route one compatible Qwen3-VL text prefill through efficient SDPA.

    Use in an isolated serial process. The caller owns runtime compatibility
    and supplies the torch and Transformers interfaces. Vision and token-by-token
    decode retain native dispatch.
    """
    original = modeling.ALL_ATTENTION_FUNCTIONS
    original_sdpa = original["sdpa"]
    modules = tuple(layer.self_attn for layer in model.model.language_model.layers)
    identities = {id(module) for module in modules}
    if len(modules) != 36 or len(identities) != 36 or any(type(m) is not modeling.Qwen3VLTextAttention for m in modules):
        raise ValueError("SDPA_TEXT_LAYER_IDENTITY")
    stats = dict(prefill_intercepted=0, decode_delegated=0, vision_delegated=0, mask_present_calls=0, samples=[])

    def dispatch(module, query, *args, **kwargs):
        if id(module) in identities:
            if query.shape[2] > 1:
                return _prefill(torch, repeat_kv, module, query, *args, stats=stats, **kwargs)
            stats["decode_delegated"] += 1
        elif type(module) is modeling.Qwen3VLVisionAttention:
            stats["vision_delegated"] += 1
        return original_sdpa(module, query, *args, **kwargs)

    local = interface()
    for key in original:
        local[key] = original[key]
    local["sdpa"] = dispatch
    modeling.ALL_ATTENTION_FUNCTIONS = local
    try:
        yield stats
    finally:
        modeling.ALL_ATTENTION_FUNCTIONS = original
