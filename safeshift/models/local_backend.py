"""Optional real CPU inference from a compatible, already acquired local checkpoint."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from safeshift.models import label_parser, native_inputs

BACKENDS = ("qwen3", "internvl35", "smolvlm2")
DEFAULT_PROMPT = (
    "Inspect the image for visible industrial hazards. Use Level01 for severe, "
    "Level02 for moderate, Level03 for minor and Level04 for no obvious hazard. "
    'Return exactly one JSON object with key "safety_level" and the selected level.'
)


@dataclass(frozen=True)
class InferenceResult:
    status: str
    label: str | None
    response: str
    continuation_tokens: int


def continuation(sequence, prompt_ids, limit):
    if sequence[:len(prompt_ids)] != prompt_ids:
        raise ValueError("NATIVE_INPUT_PREFIX_CHANGED")
    generated = sequence[len(prompt_ids):]
    if not 1 <= len(generated) <= limit:
        raise ValueError("NATIVE_GENERATED_TOKEN_COUNT")
    return generated


class LocalVLM:
    """Load trusted local files on CPU and generate one bounded greedy result."""

    def __init__(self, backend, checkpoint):
        if backend not in BACKENDS:
            raise ValueError("UNKNOWN_BACKEND")
        checkpoint = Path(checkpoint).resolve(strict=True)
        if not checkpoint.is_dir():
            raise ValueError("A_LOCAL_CHECKPOINT_DIRECTORY_IS_REQUIRED")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.backend = backend
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), local_files_only=True, trust_remote_code=False, torch_dtype=torch.float32)
        self.model.to("cpu").eval()

    def predict(self, image, prompt=DEFAULT_PROMPT):
        """Process one caller-provided PIL RGB image and return a strict label or INVALID."""
        import torch

        if self.backend == "qwen3":
            inner = self.model.model
            if hasattr(inner, "rope_deltas"):
                inner.rope_deltas = None
            if hasattr(self.model, "_cache"):
                self.model._cache = None
            inputs = native_inputs.prepare_qwen(self.processor, prompt, image)
            limit = 32
        elif self.backend == "internvl35":
            inputs = native_inputs.prepare_internvl(self.processor, self.model.config, prompt, image)
            limit = native_inputs.MAX_NEW_TOKENS
        else:
            inputs = native_inputs.prepare_smol(self.processor, prompt, image)
            limit = native_inputs.MAX_NEW_TOKENS

        prompt_ids = inputs["input_ids"][0].tolist()
        config = deepcopy(self.model.generation_config)
        for name in ("constraints", "force_words_ids", "forced_bos_token_id",
                     "forced_decoder_ids", "forced_eos_token_id"):
            setattr(config, name, None)
        with torch.inference_mode():
            result = self.model.generate(
                **inputs, generation_config=config, do_sample=False, num_beams=1,
                num_return_sequences=1, max_new_tokens=limit, return_dict_in_generate=True)
        rows = result.sequences.tolist()
        if len(rows) != 1:
            raise ValueError("NATIVE_SEQUENCE_BATCH")
        generated = continuation(rows[0], prompt_ids, limit)
        response = self.processor.tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if self.backend == "qwen3":
            parsed = label_parser.parse_classification(response)
            label = parsed.value.safety_level if parsed.success else None
        else:
            label = label_parser.parse_label(response)
        return InferenceResult("SUCCESS" if label is not None else "INVALID", label,
                               response, len(generated))
