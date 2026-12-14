import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "third_party/sam3"))

import torch
from PIL import Image
from torchvision.transforms import v2
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
import numpy as np
from utils.server_wrapper import ServerMixin, host_agent
import gc

DEFAULT_BATCH_SIZE = 4

def _to_np(t):
    """Tensor / array / None -> ndarray"""

    if t is None:
        return np.zeros((0,), dtype=np.float32)
    
    if hasattr(t, "cpu"):
        t = t.cpu().numpy()

    return np.asarray(t)


class Sam3Server(ServerMixin):

    def __init__(self) -> None:
        super().__init__()

        # Load the model
        self.model = build_sam3_image_model(
            os.path.join(_ROOT, "third_party/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
        )
        self.processor = Sam3Processor(self.model)

        self.cleanup_count = 0
        self._batch = None
        self._batch_unavailable = False

    def process_payload(self, payload: dict) -> dict:

        self.cleanup_count += 1
        if self.cleanup_count % 10 == 0:
            torch.cuda.empty_cache()
            gc.collect()

        default_threshold = self.processor.confidence_threshold
        override = payload.get("confidence_threshold")

        try:
            if override is not None:
                self.processor.set_confidence_threshold(float(override))
            prompt = payload["prompt"]

            if "images" in payload:
                images = [Image.fromarray(np.array(im, dtype=np.uint8)) for im in payload["images"]]
                batch_size = int(payload.get("batch_size") or DEFAULT_BATCH_SIZE)
                return {"result": "success",
                        "results": self._segment_many(images, prompt, batch_size)}

            image = Image.fromarray(np.array(payload["image"], dtype=np.uint8))
            return {"result": "success", **self._segment_one(image, prompt)}
        
        except Exception as e:
            return {"result": "error", "message": str(e)}
        
        finally:
            if override is not None:
                self.processor.set_confidence_threshold(default_threshold)

    def _segment_one(self, image: Image.Image, prompt: str) -> dict:

        inference_state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(state=inference_state, prompt=prompt)

        return {
            "masks": _to_np(output["masks"]),
            "boxes": _to_np(output["boxes"]),
            "scores": _to_np(output["scores"]),
        }

    def _segment_many(self, images: list, prompt: str, batch_size: int) -> list:

        if not images:
            return []
        
        if len(images) > 1 and batch_size > 1 and self._ensure_batch():
            try:
                return self._segment_batch(images, prompt, batch_size)
            
            except Exception as e:
                print(f"[sam3_server] batched inference failed ({e}); falling back to per-image")
        
        return [self._segment_one(im, prompt) for im in images]

    def _ensure_batch(self) -> bool:

        if self._batch is not None:
            return True
        
        if self._batch_unavailable:
            return False
        try:
            from sam3.eval.postprocessors import PostProcessImage
            from sam3.model.utils.misc import copy_data_to_device
            from sam3.train.data.collator import collate_fn_api
            from sam3.train.data.sam3_image_dataset import (
                Datapoint, FindQueryLoaded, InferenceMetadata,
            )
            from sam3.train.data.sam3_image_dataset import Image as SAMImage

        except Exception as e:
            print(f"[sam3_server] batched inference unavailable ({e}); serving `images` per-image")
            self._batch_unavailable = True
            return False

        self._batch = {
            "post": PostProcessImage(
                max_dets_per_img=-1,
                iou_type="segm",
                use_original_sizes_box=True,
                use_original_sizes_mask=True,
                convert_mask_to_rle=False,
                detection_threshold=self.processor.confidence_threshold,
                to_cpu=True,
            ),
            "collate": collate_fn_api,
            "to_device": copy_data_to_device,
            "classes": (Datapoint, FindQueryLoaded, SAMImage, InferenceMetadata),
        }
        return True

    def _segment_batch(self, images: list, prompt: str, batch_size: int) -> list:

        B = self._batch

        Datapoint, FindQueryLoaded, SAMImage, InferenceMetadata = B["classes"]
        post = B["post"]
        post.detection_threshold = float(self.processor.confidence_threshold)
        device = torch.device(self.processor.device)
        transform = self.processor.transform

        results = [None] * len(images)

        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            datapoints = []
            for j, pil in enumerate(chunk):
                qid = start + j
                w, h = pil.size
                tensor = transform(v2.functional.to_image(pil).to(device))
                dp = Datapoint(find_queries=[],
                               images=[SAMImage(data=tensor, objects=[], size=[h, w])])
                dp.find_queries.append(FindQueryLoaded(
                    query_text=prompt,
                    image_id=0,
                    object_ids_output=[],
                    is_exhaustive=True,
                    query_processing_order=0,
                    inference_metadata=InferenceMetadata(
                        coco_image_id=qid,
                        original_image_id=qid,
                        original_category_id=1,
                        original_size=[h, w],
                        object_id=0,
                        frame_index=0,
                    ),
                ))
                datapoints.append(dp)

            batch = B["collate"](datapoints, dict_key="batch")["batch"]
            batch = B["to_device"](batch, device, non_blocking=True)
            with torch.inference_mode():
                output = self.model(batch)
                processed = post.process_results(output, batch.find_metadatas)

            # Get the masks, bounding boxes, and scores
            for j in range(len(chunk)):
                proc = processed.get(start + j)
                if proc is None:
                    results[start + j] = {"masks": _to_np(None), "boxes": _to_np(None),
                                          "scores": _to_np(None)}
                else:
                    results[start + j] = {
                        "masks": _to_np(proc.get("masks")),
                        "boxes": _to_np(proc.get("boxes")),
                        "scores": _to_np(proc.get("scores")),
                    }
            del output, processed, batch, datapoints
        torch.cuda.empty_cache()

        return results


if __name__ == "__main__":
    server = Sam3Server()
    print("Sam3 loaded!")
    host_agent(server, name="sam3", port=int(os.environ.get("SAM3_PORT", 12184)))
