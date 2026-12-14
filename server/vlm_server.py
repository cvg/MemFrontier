import numpy as np
import torch
from utils.server_wrapper import ServerMixin, host_agent
from vlm.models import VLMModel
from vlm.inference_gemma import InferenceGemma
from vlm.inference_qwen import InferenceQwen
from transformers import set_seed

import argparse
from PIL import Image
import gc

DEFAULT_BATCH_SIZE = 5

if __name__ == "__main__":

    class VLMServer(ServerMixin):

        def __init__(self, model: str, seed: int = 42, greedy: bool = False) -> None:
            super().__init__()
            self.seed = seed

            try:
                model = VLMModel(model)
            except:
                raise ValueError(f"Unsupported VLM model: {model}")

            if model.value.lower().startswith("gemma"):
                self.model = InferenceGemma(model)

            elif model.value.lower().startswith("qwen"):
                self.model = InferenceQwen(model, greedy=greedy)

            else:
                raise ValueError(f"No local backend for VLM model: {model.value}")

            self.cleanup_count = 0

        def process_payload(self, payload: dict) -> dict:

            self.cleanup_count += 1

            if self.cleanup_count % 10 == 0:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                gc.collect()

            seed = payload.get("seed")
            set_seed(int(seed) if seed is not None else self.seed)
            prompt = payload.get("prompt", "")

            if "images" in payload:
                images = [Image.fromarray(np.array(im, dtype=np.uint8)) for im in payload["images"]]
                prompts = payload.get("prompts") or [prompt] * len(images)

                if len(prompts) != len(images):
                    return {"result": "error",
                            "message": f"{len(prompts)} prompts for {len(images)} images"}
                
                bs = max(1, int(payload.get("batch_size") or DEFAULT_BATCH_SIZE))
                responses = []

                for i in range(0, len(images), bs):
                    responses.extend(self.model.predict_batch(images[i:i + bs], prompts[i:i + bs]))
                
                return {"result": "success", "results": [{"response": r} for r in responses]}
            
            image =np.array(payload["image"], dtype=np.uint8)
            image = Image.fromarray(image)
            response = self.model.predict(image, prompt)

            return {"result": "success", "response": response}

    parser = argparse.ArgumentParser(description="VLM Server for FrontierNet")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="VLM model to use",
    )

    parser.add_argument("--seed", type=int, default=42,
                        help="torch/numpy/python seed, re-applied before every request")
    parser.add_argument("--greedy", action="store_true",
                        help="greedy decoding instead of the model's recommended sampling (qwen only)")
    parser.add_argument("--port", type=int, default=12185,
                        help="listen port (the pipeline's VLMClient expects 12185; other ports are for tests)")
    args = parser.parse_args()
    model = args.model

    set_seed(args.seed)
    server = VLMServer(model, seed=args.seed, greedy=args.greedy)
    print(f"{model} loaded!")
    host_agent(server, name="vlm", port=args.port)
