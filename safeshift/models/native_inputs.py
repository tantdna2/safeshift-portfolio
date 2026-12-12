"""Single-image preprocessing for local Qwen3-VL, InternVL3.5 and SmolVLM2."""

from safeshift.evaluation.qwen_composite import require


MAX_NEW_TOKENS = 64


def prepare_qwen(processor, prompt, image):
    """Build the native chat batch with one RGB image."""
    require(image.mode == "RGB" and min(image.size) > 0, "RGB_NONEMPTY_REQUIRED")
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt")
    require(len(inputs["input_ids"]) == 1 and "past_key_values" not in inputs, "QWEN_INDEPENDENT_BATCH1")
    return inputs


def prepare_internvl(processor, config, prompt, image):
    """Check the one-image chat template, tokens and native 448px tiles."""
    import torch

    require(image.mode == "RGB" and min(image.size) > 0, "RGB_NONEMPTY_REQUIRED")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=rendered, images=image, return_tensors="pt")
    require(rendered.count(prompt) == 1, "PROMPT_NOT_PRESERVED_ONCE")
    ids, mask, pixels = (inputs[key] for key in ("input_ids", "attention_mask", "pixel_values"))
    require(ids.ndim == 2 and ids.shape[0] == 1 and ids.dtype in (torch.int32, torch.int64),
            "INPUT_IDS_DTYPE_SHAPE")
    require(mask.shape == ids.shape and mask.dtype in (torch.bool, torch.int32, torch.int64)
            and bool((mask == 1).all()), "ATTENTION_MASK")
    require(bool((ids >= 0).all()) and bool((ids < len(processor.tokenizer)).all()), "VOCAB_RANGE")
    decoded = processor.tokenizer.decode(ids[0].tolist(), skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
    require(decoded.count(prompt) == 1, "EXPANDED_INPUT_PROMPT_CHANGED")
    require(ids.shape[1] + MAX_NEW_TOKENS <= config.text_config.max_position_embeddings,
            "CONTEXT_OVERFLOW")
    require(config.image_token_id == 151671 and processor.image_seq_length == 256,
            "INTERNVL_4B_PICTURE_TOKEN_CONTRACT")
    count = int((ids == config.image_token_id).sum())
    require(pixels.ndim == 4 and list(pixels.shape[1:]) == [3, 448, 448], "INTERNVL_TILES")
    require(1 <= pixels.shape[0] <= 13 and count == pixels.shape[0] * 256, "IMAGE_TOKEN_TILE_COUNT")
    require(pixels.device.type == "cpu" and pixels.dtype == torch.float32
            and bool(torch.isfinite(pixels).all()), "PIXELS_CPU_FLOAT32_FINITE")
    return inputs


def prepare_smol(processor, prompt, image):
    if image.mode != "RGB":
        raise ValueError("SMOL_RGB_REQUIRED")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if (rendered.count(processor.image_token) != 1 or rendered.count("<|im_start|>") != 1
            or not rendered.startswith("<|im_start|>User:<image>")
            or not rendered.endswith("<end_of_utterance>\nAssistant:")):
        raise ValueError("SMOL_SINGLE_IMAGE_CHAT_TEMPLATE")
    # The two-step image/chat API uses the template to supply
    # special tokens; no duplicate BOS. No resizing/crop override is introduced.
    inputs = processor(text=rendered, images=[image], return_tensors="pt", add_special_tokens=False)
    validate_inputs(processor, rendered, inputs)
    return inputs


def validate_inputs(processor, rendered, inputs):
    import torch
    if set(inputs) != {"input_ids", "attention_mask", "pixel_values", "pixel_attention_mask"}:
        raise ValueError("SMOL_NATIVE_INPUT_KEYS")
    ids, mask, pixels, pixel_mask = (inputs[k] for k in
                                    ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask"))
    if (ids.dtype != torch.int64 or ids.ndim != 2 or ids.shape[0] != 1
            or mask.dtype != torch.int64 or mask.shape != ids.shape or not bool((mask == 1).all())
            or bool((ids < 0).any()) or bool((ids >= len(processor.tokenizer)).any())):
        raise ValueError("SMOL_NATIVE_TOKEN_MASK_DTYPE_OR_VOCAB")
    if (pixels.ndim != 5 or pixels.shape[0] != 1 or list(pixels.shape[2:]) != [3, 384, 384]
            or pixels.dtype != torch.float32 or not bool(torch.isfinite(pixels).all())
            or pixel_mask.dtype != torch.int64 or list(pixel_mask.shape) != [1, pixels.shape[1], 384, 384]
            or not bool(((pixel_mask == 0) | (pixel_mask == 1)).all())
            or not bool((pixel_mask.sum(dim=(-1, -2)) > 0).all())):
        raise ValueError("SMOL_NATIVE_PIXEL_MASK_SHAPE_DTYPE_FINITE")
    image_tokens = int((ids == 49190).sum())
    if image_tokens != pixels.shape[1] * processor.image_seq_len:
        raise ValueError("SMOL_IMAGE_TOKEN_EXPANSION")
    base = processor.tokenizer.encode(rendered, add_special_tokens=False)
    start = base.index(49190)
    # All preceding template tokens and the complete assistant boundary survive
    # image expansion. This detects a duplicated beginning-of-text token too.
    if ids[0, :start].tolist() != base[:start] or ids[0, -32:].tolist() != base[-32:]:
        raise ValueError("SMOL_TOKEN_PREFIX_OR_ASSISTANT_BOUNDARY")
    if ids.shape[1] + MAX_NEW_TOKENS > 8192:
        raise ValueError("SMOL_NATIVE_CONTEXT_LIMIT")
    return {"image_token_id": 49190, "image_seq_len": 81, "image_tokens": image_tokens,
            "shapes": {k: list(v.shape) for k, v in inputs.items()},
            "dtypes": {k: str(v.dtype) for k, v in inputs.items()},
            "prefix_ids": ids[0, :start].tolist(), "assistant_boundary_ids": ids[0, -32:].tolist()}
