import numpy as np
from typing import Optional
from utils.server_wrapper import send_request

REQUEST_SEED = None


class VLMClient:
    def __init__(self, endpoint: str, port: int):
        self.endpoint = endpoint
        self.url = f"http://localhost:{port}/{endpoint}"

    def send_request(
        self,
        image: np.ndarray,
        prompt: str,
        **extra,
    ) -> tuple[Optional[np.ndarray], str]:
        
        if self.endpoint == "vlm" and REQUEST_SEED is not None:
            extra.setdefault("seed", REQUEST_SEED)
        result = send_request(
            self.url,
            image=image,
            prompt=prompt,
            **extra,
        )

        if result["result"] == "error":
            raise RuntimeError(f"{self.url} client error: {result['message']}")

        return result

    def send_batch_request(
        self,
        images: list,
        prompt: str,
        prompts: Optional[list] = None,
        **extra,
    ) -> dict:
        
        if self.endpoint == "vlm" and REQUEST_SEED is not None:
            extra.setdefault("seed", REQUEST_SEED)

        if prompts is not None:
            if len(prompts) != len(images):
                raise ValueError(f"{len(prompts)} prompts for {len(images)} images")
            extra["prompts"] = list(prompts)
            
        result = send_request(
            self.url,
            images=[np.asarray(im, dtype=np.uint8) for im in images],
            prompt=prompt,
            **extra,
        )

        if result["result"] == "error":
            raise RuntimeError(f"{self.url} client error: {result['message']}")

        return result
