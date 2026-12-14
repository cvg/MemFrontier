from transformers import pipeline
import torch
from PIL import Image
from vlm.inference_base import InferenceBase
from vlm.models import VLMModel


class InferenceGemma(InferenceBase):
    def __init__(self, model_name: VLMModel) -> None:
        if not model_name.value.lower().startswith("gemma"):
            raise ValueError(
                f"Unsupported model for InferenceGemma: {model_name.value}"
            )
            
        model = model_name.value.replace("-local", "")

        path = "google/" + model
        self.pipe = pipeline(
            "image-text-to-text",
            model=path,
            device="cuda",
            torch_dtype=torch.bfloat16,
        )

    def predict(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are an assistant for an object-goal navigation pipeline based on visual frontiers. You will help the agent by answering questions about frontiers that could lead to the target object, and by identifying whether the target object is present in the image. Always follow the exact output format specified in each request.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        output = self.pipe(text=messages, max_new_tokens=500)
        return output[0]["generated_text"][-1]["content"]
