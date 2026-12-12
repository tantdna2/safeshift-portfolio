"""Dispatch and layout tests using fake tensors and an in-memory kernel."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from safeshift.models.sdpa_prefill import decoder_prefill_guard


class Tensor:
    def __init__(self, shape, *, contiguous=False, dtype="fp16"):
        self.shape, self.dtype = shape, dtype
        self.unit_stride = contiguous
        self.device, self.is_cuda = "fake-device", True
        self.ndim = len(shape)

    def stride(self, index=None):
        strides = (1, 1, 1, 1 if self.unit_stride else 2)
        return strides if index is None else strides[index]

    def storage_offset(self):
        return 0

    def contiguous(self):
        return Tensor(self.shape, contiguous=True, dtype=self.dtype)

    def transpose(self, left, right):
        shape = list(self.shape)
        shape[left], shape[right] = shape[right], shape[left]
        return Tensor(tuple(shape), dtype=self.dtype)

    def __getitem__(self, indices):
        return Tensor((*self.shape[:3], indices[-1].stop), dtype=self.dtype)


class TextAttention:
    num_key_value_groups = 4
    is_causal = True


class VisionAttention:
    pass


class PrefillTests(unittest.TestCase):
    def test_efficient_text_prefill_repairs_layout_and_restores_dispatch(self):
        n = 8
        q = Tensor((1, 32, n, 128))
        k = Tensor((1, 8, n, 128))
        mask = Tensor((1, 1, n, n + 3), dtype="bool")
        kernel = Mock(return_value=q)
        use_kernel = Mock(side_effect=lambda backend: nullcontext())
        torch = SimpleNamespace(float16="fp16", float32="fp32", bool="bool", nn=SimpleNamespace(
            attention=SimpleNamespace(sdpa_kernel=use_kernel,
                                      SDPBackend=SimpleNamespace(EFFICIENT_ATTENTION="efficient")),
            functional=SimpleNamespace(scaled_dot_product_attention=kernel)))
        repeat_kv = Mock(side_effect=lambda tensor, groups: Tensor((1, groups * 8, n, 128)))
        layers = [SimpleNamespace(self_attn=TextAttention()) for _ in range(36)]
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
        default = Mock(return_value="native")
        registry = {"sdpa": default}
        modeling = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry, Qwen3VLTextAttention=TextAttention,
                                  Qwen3VLVisionAttention=VisionAttention)
        with self.assertRaisesRegex(ValueError, "SDPA_TEXT_PREFILL_CONTRACT"):
            with decoder_prefill_guard(model, torch=torch, repeat_kv=repeat_kv,
                                       interface=dict, modeling=modeling) as stats:
                dispatch = modeling.ALL_ATTENTION_FUNCTIONS["sdpa"]
                first = layers[0].self_attn
                out, weights = dispatch(first, q, k, k, mask, scaling=128 ** -0.5)
                self.assertEqual(out.shape, (1, n, 32, 128))
                self.assertTrue(out.unit_stride)
                self.assertIsNone(weights)
                self.assertEqual(repeat_kv.call_count, 2)
                use_kernel.assert_called_once_with("efficient")
                args, kwargs = kernel.call_args
                self.assertTrue(all(tensor.unit_stride for tensor in args))
                self.assertEqual(kwargs["attn_mask"].shape[-1], n)
                self.assertFalse(kwargs["is_causal"])
                self.assertFalse(kwargs["enable_gqa"])
                self.assertEqual(dispatch(first, Tensor((1, 32, 1, 128))), "native")
                self.assertEqual(dispatch(VisionAttention(), q), "native")
                self.assertEqual((stats["prefill_intercepted"], stats["decode_delegated"],
                                  stats["vision_delegated"]), (1, 1, 1))
                dispatch(first, q, k, k, mask, dropout=0.1, scaling=128 ** -0.5)
        self.assertIs(modeling.ALL_ATTENTION_FUNCTIONS, registry)
