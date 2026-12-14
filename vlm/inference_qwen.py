import re

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from vlm.inference_base import InferenceBase
from vlm.models import VLMModel

QWEN_HF_IDS = {
    VLMModel.QWEN3_5_2B_LOCAL: "Qwen/Qwen3.5-2B",
    VLMModel.QWEN3_5_4B_LOCAL: "Qwen/Qwen3.5-4B",
    VLMModel.QWEN3_5_9B_LOCAL: "Qwen/Qwen3.5-9B",
    VLMModel.QWEN3_VL_2B_LOCAL: "Qwen/Qwen3-VL-2B-Instruct",
    VLMModel.QWEN3_VL_4B_LOCAL: "Qwen/Qwen3-VL-4B-Instruct",
    VLMModel.QWEN3_VL_8B_LOCAL: "Qwen/Qwen3-VL-8B-Instruct",
}

SYSTEM_PROMPT = (
    "You are an assistant for an object-goal navigation pipeline based on visual "
    "frontiers. You will help the agent by answering questions about frontiers that "
    "could lead to the target object, and by identifying whether the target object is "
    "present in the image. Always follow the exact output format specified in each "
    "request. Answer directly, without any reasoning preamble."
)

# The image processor's size limits are pixel counts, not side lengths.
MIN_PIXELS = 32 * 32
MAX_PIXELS = 1280 * 1280

# Sampling settings recommended on the Qwen model cards.
SAMPLING_KWARGS = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
GREEDY_KWARGS = dict(do_sample=False)

THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class InferenceQwen(InferenceBase):
    def __init__(
        self,
        model_name: VLMModel,
        max_pixels: int = MAX_PIXELS,
        max_new_tokens: int = 500,
        greedy: bool = False,
    ) -> None:
        if model_name not in QWEN_HF_IDS:
            raise ValueError(f"Unsupported model for InferenceQwen: {model_name.value}")
        path = QWEN_HF_IDS[model_name]

        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.image_processor.size = {
            "shortest_edge": MIN_PIXELS,
            "longest_edge": int(max_pixels),
        }
        self.processor.tokenizer.padding_side = "left"

        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda"
        ).eval()

        self.max_new_tokens = max_new_tokens
        self.gen_kwargs = GREEDY_KWARGS if greedy else SAMPLING_KWARGS
        self.template_kwargs = {"enable_thinking": False} if "Qwen3.5" in path else {}

    def predict(self, image: Image.Image, prompt: str) -> str:
        return self._generate([image], [prompt])[0]

    def predict_batch(self, images: list, prompts: list) -> list:
        if len(images) == 1:
            return self._generate(images, prompts)
        try:
            return self._generate(images, prompts)
        except Exception as e:
            print(f"[InferenceQwen] batched generate failed ({e}); answering one by one")
            return [self.predict(im, pr) for im, pr in zip(images, prompts)]

    @staticmethod
    def _messages(image: Image.Image, prompt: str) -> list:
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    @torch.inference_mode()
    def _generate(self, images: list, prompts: list) -> list:
        """One reply per (image, prompt), all in a single generate() call."""
        inputs = self.processor.apply_chat_template(
            [self._messages(im, pr) for im, pr in zip(images, prompts)],
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
            **self.template_kwargs,
        ).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.processor.tokenizer.eos_token_id,
            **self.gen_kwargs,
        )

        prompt_len = inputs["input_ids"].shape[1]
        texts = self.processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        return [THINK_BLOCK.sub("", t).strip() for t in texts]
