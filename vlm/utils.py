from __future__ import annotations

import os


def _load_dotenv():
    """Read value from .env"""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                value = value.split(" #")[0].strip().strip("\"'")
                os.environ.setdefault(key.replace("export ", "").strip(), value)


_load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or None
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or None

SAM3_PORT = int(os.environ.get("SAM3_PORT", 12184))

import io
import json
import numpy as np
import PIL.Image
from google import genai
from google.genai import types
from vlm.client import VLMClient
import base64
import re
import cv2
from concurrent.futures import ThreadPoolExecutor

from vlm.models import VLMModel, SegmentationModel, is_google_api, is_openai_api

COMPOSITIONS = {1: (1, 1), 2: (2, 1), 4: (2, 2), 6: (2, 3), 8: (2, 4), 9: (3, 3)}
COMPRESSION = 0.5


# VLM calls
def _as_rgb_array(img) -> np.ndarray:
    return np.asarray(img.convert("RGB")) if isinstance(img, PIL.Image.Image) else np.asarray(img)


def _openai_content(parts: list) -> list[dict]:
    """`parts` as OpenAI message content: text as is, images as base64 JPEG."""
    content = []
    for p in parts:
        if isinstance(p, str):
            content.append({"type": "text", "text": p})
        else:
            buf = io.BytesIO()
            PIL.Image.fromarray(_as_rgb_array(p)).save(buf, format="JPEG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return content


def _tile_images(images: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Tile RGB images into one 2-column grid, for local VLMs that take a
    single image per request
    """

    imgs = images[:4]

    if len(imgs) == 1:
        return imgs[0], 1
    
    h = imgs[0].shape[0]
    resized = []

    for img in imgs:
        if img.shape[0] != h:
            scale = h / img.shape[0]
            img = cv2.resize(img, (int(img.shape[1] * scale), h))
        resized.append(img)

    if len(resized) % 2 != 0:
        resized.append(np.zeros_like(resized[0]))

    rows = [np.concatenate(resized[i:i+2], axis=1) for i in range(0, len(resized), 2)]
    max_w = max(r.shape[1] for r in rows)
    padded = [np.pad(r, ((0, 0), (0, max_w - r.shape[1]), (0, 0))) if r.shape[1] < max_w else r for r in rows]
    
    return np.concatenate(padded, axis=0), len(imgs)


def to_single_image_prompt(parts: list) -> tuple[np.ndarray, str]:
    """Flatten a list of parts into a single image grid and text."""

    images = [_as_rgb_array(p) for p in parts if not isinstance(p, str)]
    texts = [p for p in parts if isinstance(p, str)]

    if not images:
        raise ValueError("to_single_image_prompt: no image in parts")
    
    grid, n = _tile_images(images)
    text = "\n".join(texts)

    if n > 1:
        cells = ["top-left", "top-right", "bottom-left", "bottom-right"]
        where = ", ".join(f"Image {k + 1} {cells[k]}" for k in range(n))
        text += f"\n(All images are tiled into one grid in reading order: {where}.)"

    return grid, text


def is_local_vlm(vlm_model) -> bool:

    if vlm_model is None:
        return True
    
    if isinstance(vlm_model, str):
        vlm_model = VLMModel(vlm_model)

    return not (is_openai_api(vlm_model) or is_google_api(vlm_model))


def _call_vlm(vlm_model: VLMModel, parts: list) -> str:
    """Send one list to the configured VLM and return the raw reply text."""
    if isinstance(vlm_model, str):
        vlm_model = VLMModel(vlm_model)

    if is_openai_api(vlm_model):
        from openai import OpenAI

        if OPENAI_API_KEY is None:
            raise ValueError("OPENAI_API_KEY is not set (put it in .env).")
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=vlm_model.value,
            messages=[{"role": "user", "content": _openai_content(parts)}],
        )

        return response.choices[0].message.content

    if is_google_api(vlm_model):
        if GEMINI_API_KEY is None:
            raise ValueError("GEMINI_API_KEY is not set (put it in .env).")
        
        client = genai.Client(api_key=GEMINI_API_KEY)
        contents = [p if isinstance(p, str) else PIL.Image.fromarray(_as_rgb_array(p)) for p in parts]
        response = client.models.generate_content(
            model=vlm_model.value, contents=contents,
            config=types.GenerateContentConfig(response_mime_type="application/json"))
        
        return response.text

    grid, text = to_single_image_prompt(parts)
    response = VLMClient("vlm", port=12185).send_request(image=grid, prompt=text)

    return response.get("response", "")


def _call_vlm_batch(vlm_model, parts_list: list, workers: int = 8) -> list:
    if isinstance(vlm_model, str):
        vlm_model = VLMModel(vlm_model)

    if not parts_list:
        return []
    
    if not is_local_vlm(vlm_model):
        def _one(parts):
            try:
                return _call_vlm(vlm_model, parts)
            except Exception as e:
                return e
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(parts_list)))) as pool:

            return list(pool.map(_one, parts_list))
        
    grids, texts = zip(*(to_single_image_prompt(parts) for parts in parts_list))

    result = VLMClient("vlm", port=12185).send_batch_request(
        list(grids), texts[0], prompts=list(texts))
    results = result.get("results")

    if results is None or len(results) != len(texts):
        raise RuntimeError(f"vlm server returned {0 if results is None else len(results)} "
                           f"results for {len(texts)} images (server predates batching?)")
    
    return [r.get("response", "") for r in results]


def _strip_json(text: str) -> str:

    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[-1]
    if "```" in text:
        text = text.split("```")[0].strip()

    return text


# Prompts
_PROB_SENTENCE = " Keep probabilities either close to 0 for absent or close to 1 for present. "
_REASON_SENTENCE = " Add one sentence of reasoning. "


def presence_exclusion(what: str = "object") -> str:
    return (f" If the {what} is a photo or painting, reflected on a mirror, behind a glass window or door, "
            f"overally unreachable, barely visible or mostly occluded it should not be considered present.")


def visibility_clause(subject: str = "the object") -> str:
    return (f'Also give "visibility": an integer from 0 to 10 for how large and unoccluded {subject} '
            f'appears (0 = not visible, 5 = small or partially occluded, 10 = large and clearly visible). ')


def json_format_sentence(with_visibility: bool = False, as_list: bool = False) -> str:
    fmt = ('{"probability": 0.9, "visibility": 7, "reason": "reason"}' if with_visibility
           else '{"probability": 0.9, "reason": "reason"}')
    head = ("Return a JSON list with one dictionary. Format: " if as_list
            else "Return a JSON dictionary. Format: ")
    return head + fmt


def category_prompt_rules(target_object: str) -> tuple[str, str]:
    """GOAT category disambiguation used by the explorer."""

    split = target_object.split("_special_")
    special = None

    if len(split) > 1:
        special = split[1]
        target_object = split[0]

    addition = ""

    if target_object.lower() == "sofa" or target_object.lower() == "loveseat":
        target_object = "sofa"
        addition = ", consider only wide sofas, loveseats and sectionals, that can clearly seat two or more people, not single-seat chairs or armchairs"
    elif "bed" in target_object.lower():
        addition = ", consider only full beds with clearly visible mattresses and/or bedding, not sofas or couches"
    elif target_object.lower() == "chair":
        addition = ", consider only single-seat chairs and stools, not sofas, armchairs, long wooden benches or exercising chairs"
    elif "screen" in target_object.lower() or "monitor" in target_object.lower():
        addition = ", consider only televisions and computer monitors, not electronic displays like tablets or kitchen appliances"
    elif "plant" in target_object.lower():
        addition = ", consider only plants and flowers in pots and vases, artificial flower arrangements are acceptable too. Do not consider paintings or photos of plants, or decorative branch arrangements without leaves or flowers"
    elif "toilet" in target_object.lower():
        addition = ", consider only adult toilets, not child or portable toilets"

    if "queen" in target_object.lower():
        target_object = "bed"

    if special is not None and special == "no_purple_flowers":
        addition += ", do not consider purple flowers on top of a golden table"

    return target_object, addition


def target_presence_prompt(target_object: str, is_description: bool = False,
                           with_visibility: bool = False) -> str:
    
    if is_description:
        vis_subject = "the described object"
        body = (
            f"Based on this image, estimate the probability that the specific object matching this description is in the field of view of the camera, in-frame and within a distance of five meters: '{target_object}'."
            " Several objects of the same category may exist; only the instance whose described neighbours, relations or attributes are confirmed counts."
            " If the category is visible but the described neighbours are absent or contradict the description, treat it as absent."
            + presence_exclusion("object")
        )
    else:
        target_object, addition = category_prompt_rules(target_object)
        vis_subject = f"the {target_object}"
        body = (
            f"Based on this image, estimate the probability that a {target_object} is in the field of view of the camera, in-frame and within a distance of five meters{addition}."
            + presence_exclusion(target_object)
        )

    prompt = body + _PROB_SENTENCE + _REASON_SENTENCE

    if with_visibility:
        prompt += visibility_clause(vis_subject)

    return prompt + json_format_sentence(with_visibility, as_list=True)


def image_goal_message(goal_rgb: np.ndarray, right_rgb: np.ndarray, with_visibility: bool = False,
                     right_desc: str = "the CURRENT view from the robot's camera",
                     right_name: str = "the current view") -> list:

    body = (
        "Image 1 is a GOAL image showing a target object or area. "
        f"Image 2 is {right_desc}. "
        f"Estimate the probability that {right_name} (Image 2) shows the same "
        "object or area depicted in the goal image (Image 1), in-frame and within five meters. "
        "Focus on whether the same specific object instance is visible, not just the same "
        "category. Differences in viewpoint, distance and lighting are expected. "
        "If the object is reflected in a mirror, behind glass, in a photo/painting, "
        "barely visible or mostly occluded, it should not be considered present."
    )

    tail = (
        _PROB_SENTENCE + _REASON_SENTENCE
        + (visibility_clause("the object in Image 2") if with_visibility else "")
        + json_format_sentence(with_visibility, as_list=False)
    )

    return [
        body,
        "Image 1 - GOAL image. It shows the target object.", goal_rgb,
        f"Image 2 - {right_desc}.", right_rgb,
        tail,
    ]


# Target detection
def parse_probability_response(raw: str, threshold: float = 0.7) -> dict:

    raw = (raw or "").strip()
    visibility = None
    reason = ""

    try:
        data = json.loads(_strip_json(raw))
        if isinstance(data, list):
            data = data[0] if data and isinstance(data[0], dict) else None

        if not isinstance(data, dict):
            raise ValueError("Unexpected JSON structure.")
        
        probability = float(data.get("probability", 0.0))
        reason = str(data.get("reason", ""))
        vis_raw = data.get("visibility")

        if vis_raw is not None:
            try:
                visibility = float(np.clip(float(vis_raw) / 10.0, 0.0, 1.0))

            except (TypeError, ValueError):
                visibility = None

    except Exception:
        text = raw.lower()
        said_yes = text.startswith("yes")
        match = re.search(r'0?\.\d+', text)
        probability = float(match.group()) if match else (1.0 if said_yes else 0.0)

    return {"response": raw, "confidence": probability, "detected": probability >= float(threshold),
            "visibility": visibility, "reason": reason}


def detect_target_object(
    rgb: np.ndarray,
    target_object: str,
    vlm_model: VLMModel,
    is_description: bool = False,
    prompt: str | None = None,
    parts: list | None = None,
) -> tuple[bool, dict, str]:
    """
    Given an image and a target object (e.g., 'bathroom', 'toy'), use a VLM to estimate
    the probability and reasoning for the target object being present.

    Args:
        rgb: (np.ndarray): Input RGB image (H, W, 3).
        target_object (str): The object to be searched for (e.g., "bathroom").
        vlm_model (VLMModel): The VLM to query.

    Returns:
        bool: Success
        dict: The probability and reasoning for the target object being present.
        str: raw_response
    """

    if parts is None:
        if prompt is None:
            prompt = target_presence_prompt(target_object, is_description=is_description)
        parts = [prompt, rgb]

    response_text = _call_vlm(vlm_model, parts)
    print("Raw Response:", response_text)
    raw_response = _strip_json(response_text)

    try:
        output = json.loads(raw_response)

        if isinstance(output, dict):
            return True, output, raw_response
        
        elif isinstance(output, list) and len(output) > 0 and isinstance(output[0], dict):
            return True, output[0], raw_response
        else:
            print("Unexpected JSON structure.")
            return False, {"probability": 0.0, "reason": "Unexpected JSON structure."}, raw_response
    
    except json.JSONDecodeError as e:
        print("Failed to decode JSON:", e)

        return False, {"probability": 0.0, "reason": "Failed to decode JSON."}, raw_response


def verify_image_goal(
    rgb_current: np.ndarray,
    rgb_goal: np.ndarray,
    vlm_model: VLMModel,
) -> tuple[bool, dict, str]:
    """Compare the current observation against a goal image using a VLM."""
    return detect_target_object(rgb_current, "", vlm_model,
                                parts=image_goal_message(rgb_goal, rgb_current))


# Frontier detection and scoring
def _frontier_target_phrase(target: str, is_description: bool = False,
                            goal_image: np.ndarray | None = None) -> str:
    """What a frontier is scored against in the frontier prompts."""

    if goal_image is not None:

        return ("the specific object or area shown in the GOAL image (Image 1) -- "
                "the same instance, not merely the same category")
    
    target =target.split("_special_")[0].strip()

    if is_description:
        return f"an object matching the description: '{target}'"
    
    return f"a {target}"


def _frontier_goal_message(prompt: str, goal_image: np.ndarray, frontier_rgb: np.ndarray) -> list:
    """Image goal frontier scoring as one message."""

    return [
        "Image 1 - GOAL image. It shows the target object or area the robot must reach.",
        goal_image,
        "Image 2 - the CURRENT view from the robot's camera with labeled frontier markers.",
        frontier_rgb,
        prompt,
    ]


def _recover_frontier_json(raw: str, labels: list) -> dict | None:
    """Fallback parser for malformed frontier JSON."""
    
    stripped = raw.strip()

    if stripped and stripped[0] != '{':
        raw = '{' + stripped + '}'

        try:
            result = json.loads(raw)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    def _extract_obj(s: str, start: int) -> tuple[str, int] | None:
        """Return (obj_str, end_idx) for the JSON object."""
        depth = 0
        in_str = False
        escape = False
        i = start

        while i < len(s):
            c = s[i]
            if escape:
                escape = False
            elif c == '\\' and in_str:
                escape = True
            elif c == '"':
                in_str = not in_str
            elif not in_str:
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        return s[start:i + 1], i + 1
            i += 1
        return None

    result: dict = {}
    label_set = set(labels)

    for label in labels:
        key_str = f'"{label}"'
        pos = 0
        while True:
            idx = raw.find(key_str, pos)
            if idx == -1:
                break
            colon = raw.find(':', idx + len(key_str))
            if colon == -1:
                break
            brace = raw.find('{', colon)
            if brace == -1:
                break
            extracted = _extract_obj(raw, brace)
            if extracted is None:
                pos = idx + 1
                continue
            obj_str, _ = extracted
            try:
                obj = json.loads(obj_str)
                if isinstance(obj, dict):
                    result[label] = obj
                    break
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            pos = idx + 1

    for key in list(result.keys()):
        val = result[key]
        if not isinstance(val, dict):
            continue
        for nested_label in list(label_set):
            if nested_label == key or nested_label in result:
                continue
            if nested_label in val and isinstance(val[nested_label], dict):
                result[nested_label] = val.pop(nested_label)

    return result if result else None


def detect_frontiers_with_descriptions(
    rgb_image: np.ndarray,
    labels: list,
    target_object: str,
    vlm_model: VLMModel,
    is_description: bool = False,
    with_descriptions: bool = True,
    goal_image: np.ndarray | None = None,
) -> tuple[bool, dict, dict, str]:
    """ Frontier scoring with optional descriptions for scene memory."""

    target_phrase = _frontier_target_phrase(target_object, is_description, goal_image)
    frame_ref = "Image 2" if goal_image is not None else "an image"

    prob_field = (
        f"\"probability\": float 0–1. How likely is it that moving toward this frontier "
        f"leads to (or is already near) {target_phrase}? Consider longer-term navigation, "
        f"not just immediate visibility. Unlabeled frontiers default to 0.5. "
        f"Any frontier leading to stairs, a staircase, or any floor-level change must get "
        f"probability ≤ 0.05 — the robot must stay on the current floor."
    )
    reason_field = "\"reason\": a short explanation of the probability."

    if with_descriptions:
        prompt = (
            f"You are shown {frame_ref} with labeled frontier markers {labels}. "
            f"Each frontier marks the boundary between explored and unexplored space.\n\n"
            f"For EACH frontier label return FOUR fields:\n\n"
            f"1. {prob_field}\n\n"
            f"2. {reason_field}\n\n"
            f"3. \"description\": a short target-agnostic phrase naming the most likely ROOM TYPE "
            f"beyond this frontier (e.g. 'kitchen', 'bedroom', 'bathroom', 'living room', "
            f"'dining room', 'hallway', 'stairwell'). Use direct evidence when visible "
            f"(stove/sink → kitchen, bed → bedroom, toilet/tub → bathroom, stairs → stairwell); "
            f"otherwise INFER a best guess from context: glimpsed furniture, flooring, lighting, "
            f"door style, and typical home layout (a door off a kitchen often leads to a dining "
            f"room or pantry; doors along a hallway are usually bedrooms or bathrooms). Prefer a "
            f"specific room name over generic terms — fall back to 'room', 'doorway', or "
            f"'indoor area' only when there is truly no cue at all. "
            f"Do NOT use the words 'unexplored' or 'frontier'.\n\n"
            f"4. \"keywords\": list of 1–5 lowercase keywords: the room-type guess from the "
            f"description, plus objects that are visible or strongly implied by that room type. "
            f"Do NOT pad with objects you cannot justify.\n\n"
            f"Return ONLY a JSON object covering all labels {labels}. Format:\n"
            f'{{"A": {{"probability": 0.8, "reason": "reason", "description": "kitchen", "keywords": ["kitchen", "stove"]}}, '
            f'"B": {{"probability": 0.2, "reason": "reason", "description": "hallway", "keywords": ["hallway", "door"]}}}}'
        )
    else:
        prompt = (
            f"You are shown {frame_ref} with labeled frontier markers {labels}. "
            f"Each frontier marks the boundary between explored and unexplored space.\n\n"
            f"For EACH frontier label return TWO fields:\n\n"
            f"1. {prob_field}\n\n"
            f"2. {reason_field}\n\n"
            f"Return ONLY a JSON object covering all labels {labels}. Format:\n"
            f'{{"A": {{"probability": 0.8, "reason": "reason"}}, '
            f'"B": {{"probability": 0.2, "reason": "reason"}}}}'
        )

    if goal_image is not None:
        parts = _frontier_goal_message(prompt, goal_image, rgb_image)
    else:
        parts = [prompt, rgb_image]
    response_text = _call_vlm(vlm_model, parts)
    print("Raw Response:", response_text)

    raw = _strip_json(response_text)

    _FALLBACK_PROB = {"probability": 0.5, "reason": ""}
    _FALLBACK_DESC = {"description": "unexplored area", "keywords": []}

    try:
        result = json.loads(raw)
        if not isinstance(result, dict):
            if isinstance(result, list) and result and isinstance(result[0], dict):
                result = result[0]
            else:
                return False, {}, {}, raw
            
    except json.JSONDecodeError as e:
        print("Failed to decode JSON:", e)
        result = _recover_frontier_json(raw, labels)

        if not result:
            return False, {}, {}, raw
        
        print(f"[JSON recovery] recovered {list(result.keys())} from malformed response")

    probs: dict = {}
    descs: dict = {}

    for label in labels:
        entry = result.get(label)
        if not isinstance(entry, dict):
            probs[label] = [_FALLBACK_PROB["probability"], _FALLBACK_PROB["reason"]]
            descs[label] = dict(_FALLBACK_DESC)
            continue

        prob = float(entry.get("probability", 0.5))
        probs[label] = [prob, str(entry.get("reason", "")).strip()]
        if not with_descriptions:
            descs[label] = dict(_FALLBACK_DESC)
            continue

        raw_desc = str(entry.get("description", "")).strip()
        kws_raw = entry.get("keywords") or []
        kws = [str(k).strip().lower() for k in kws_raw if isinstance(k, str) and str(k).strip()]
        seen: set = set()
        kws_unique: list = []

        for k in kws:
            if k not in seen:
                seen.add(k)
                kws_unique.append(k)
        descs[label] = {
            "description": f"unexplored {raw_desc}" if raw_desc else "unexplored area",
            "keywords": kws_unique[:5],
        }

    return True, probs, descs, raw


def score_frontiers_vlm(
    rgb_images: list,
    target: str,
    vlm_model: VLMModel,
    is_description: bool = False,
    goal_image: np.ndarray | None = None,
    workers: int = 8,
) -> list[tuple[float, str]]:
    """Batched scoring of scene-memory frontiers, one SoM marker per image."""

    if isinstance(vlm_model, str):
        vlm_model = VLMModel(vlm_model)

    if not rgb_images:
        return []

    target_phrase = _frontier_target_phrase(target, is_description, goal_image)
    frame_ref = "Image 2" if goal_image is not None else "an image"
    prompt = (
        f"You are shown {frame_ref} with a single labeled frontier marker (a circled letter). "
        f"The frontier marks the boundary between explored and unexplored space.\n\n"
        f"Return TWO fields:\n\n"
        f"1. \"probability\": float 0–1. How likely is it that moving toward this frontier "
        f"leads to (or is already near) {target_phrase}? Consider longer-term navigation, "
        f"not just immediate visibility. Judge only the marked frontier, not other openings "
        f"in the image. If uncertain, default to 0.5. "
        f"Any frontier leading to stairs, a staircase, or any floor-level change must get "
        f"probability ≤ 0.05 — the robot must stay on the current floor.\n\n"
        f"2. \"reason\": a short explanation of the probability.\n\n"
        f"Return ONLY a JSON object. Format:\n"
        f'{{"probability": 0.7, "reason": "reason"}}'
    )
    try:
        if goal_image is not None:
            parts_list = [_frontier_goal_message(prompt, goal_image, im) for im in rgb_images]
        else:
            parts_list = [[prompt, im] for im in rgb_images]
        responses = _call_vlm_batch(vlm_model, parts_list, workers)

    except Exception as e:
        return [(0.5, f"error: {e}")] * len(rgb_images)

    scores = []
    for response in responses:
        try:
            if isinstance(response, Exception):
                scores.append((0.5, f"error: {response}"))
                continue

            result = json.loads(_strip_json(response))
            prob = float(result.get("probability", 0.5))
            scores.append((float(np.clip(prob, 0.0, 1.0)), str(result.get("reason", ""))))

        except Exception:
            scores.append((0.5, "parse error"))

    return scores


# Segmentation
def segment_target_object(
    rgb_composition: np.ndarray,
    target_object: str,
    segmentation_model: SegmentationModel,
    n_images: int = 1,
    is_description: bool = False,
    object_category: str = None,
    full_image: bool = False,
    sam3_confidence_threshold: float | None = None,
) -> tuple[list[dict], PIL.Image.Image]:
    """Segment the target in one image (or composition grid) with SAM3."""

    if isinstance(segmentation_model, str):
        segmentation_model = SegmentationModel(segmentation_model)

    image = PIL.Image.fromarray(rgb_composition)

    if not is_description:
        target_object = target_object.split("_special_")[0]

    client = VLMClient("sam3", port=SAM3_PORT)

    # Image goals get target object
    sam3_prompt = object_category if object_category else target_object
    request_kwargs = {"image": np.array(image), "prompt": sam3_prompt}

    if sam3_confidence_threshold is not None:
        request_kwargs["confidence_threshold"] = float(sam3_confidence_threshold)
    response = client.send_request(**request_kwargs)

    if response["result"] != "success":
        print("SAM3 segmentation failed:", response.get("message", "Unknown error"))
        return [], image

    return _parse_sam3_segmentation_output(
        response["masks"], response["boxes"], image, n_images, sam3_prompt,
        full_image=full_image, scores=response.get("scores"),
    )


def segment_target_objects_batch(
    images: list[np.ndarray],
    target_object: str,
    segmentation_model: SegmentationModel,
    is_description: bool = False,
    object_category: str = None,
    sam3_confidence_threshold: float | None = None,
    batch_size: int = 4,
) -> list[tuple[list[dict], PIL.Image.Image]]:
    """batch segmentation of target objects in a list of images."""

    if isinstance(segmentation_model, str):
        segmentation_model = SegmentationModel(segmentation_model)

    if not images:
        return []

    if not is_description:
        target_object = target_object.split("_special_")[0]
    sam3_prompt = object_category if object_category else target_object
    arrays = [np.asarray(im, dtype=np.uint8) for im in images]

    request_kwargs = {"batch_size": int(batch_size)}

    if sam3_confidence_threshold is not None:
        request_kwargs["confidence_threshold"] = float(sam3_confidence_threshold)
    client = VLMClient("sam3", port=SAM3_PORT)

    try:
        response = client.send_batch_request(arrays, sam3_prompt, **request_kwargs)
        if response.get("result") != "success":
            raise RuntimeError(response.get("message", "Unknown error"))
    except RuntimeError as e:

        print(f"SAM3 batch request failed ({e}); segmenting {len(arrays)} images one by one")
        return [
            segment_target_object(
                rgb_composition=a, target_object=target_object,
                segmentation_model=segmentation_model, n_images=1,
                is_description=is_description, object_category=object_category,
                full_image=True, sam3_confidence_threshold=sam3_confidence_threshold,
            )
            for a in arrays
        ]

    per_image = response.get("results") or []

    if len(per_image) != len(arrays):
        print(f"SAM3 batch segmentation returned {len(per_image)} results for {len(arrays)} images")
    out = []

    for i, a in enumerate(arrays):
        pil = PIL.Image.fromarray(a)
        res = per_image[i] if i < len(per_image) else None
        if not res:
            out.append(([], pil))
            continue
        out.append(_parse_sam3_segmentation_output(
            res.get("masks", []), res.get("boxes", []), pil, 1, sam3_prompt,
            full_image=True, scores=res.get("scores"),
        ))

    return out


def _parse_sam3_segmentation_output(
    masks: list,
    boxes: list,
    image: PIL.Image.fromarray,
    n_images: int,
    prompt: str,
    full_image: bool = False,
    scores: list | None = None,
) -> list[dict]:

    output_masks = []

    combined = np.array(image.convert("RGBA"))

    # Process each mask
    for i, mask in enumerate(masks):
        try:
            mask = np.array(mask)
            if mask.ndim == 3:
                mask = mask[0]
            box = boxes[i]
            x0 = np.clip(int(box[0]), 0, image.size[0])
            y0 = np.clip(int(box[1]), 0, image.size[1])
            x1 = np.clip(int(box[2]), 0, image.size[0])
            y1 = np.clip(int(box[3]), 0, image.size[1])

            # Skip invalid boxes
            if y0 >= y1 or x0 >= x1:
                continue

            color = [255, 0, 0, 200]

            if full_image:
                orig_w, orig_h = image.size
                thresholded_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                inside = np.asarray(mask[y0:y1, x0:x1]).astype(bool)
                thresholded_mask[y0:y1, x0:x1][inside] = 1
                combined[y0:y1, x0:x1][inside] = color
                grid_index = 0
            else:
                # Composition grid
                orig_w, orig_h = image.size
                rows, cols = COMPOSITIONS[n_images]
                orig_h = int(orig_h / (rows * COMPRESSION))
                orig_w = int(orig_w / (cols * COMPRESSION))

                center = [int((x0 + x1) / 2), int((y0 + y1) / 2)]

                # Find which of the image in the grid the center falls into
                grid_w = image.size[0] / cols
                grid_h = image.size[1] / rows
                grid_row = min(int(center[1] / grid_h), rows - 1)
                grid_col = min(int(center[0] / grid_w), cols - 1)
                grid_index = grid_row * cols + grid_col

                thresholded_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        if mask[y, x]:
                            combined[y, x, :4] = color
                            orig_x = int((x / COMPRESSION) % orig_w)
                            orig_y = int((y / COMPRESSION) % orig_h)
                            thresholded_mask[orig_y, orig_x] = 1

            score = None
            if scores is not None and i < len(scores):
                try:
                    score = float(scores[i])
                except (TypeError, ValueError):
                    score = None
            mask_object = {"label": prompt, "mask": thresholded_mask, "image_index": grid_index,
                           "score": score}
            output_masks.append(mask_object)

        except Exception as e:
            print(f"Error processing mask: {e}")
            print("Item causing error:", i)
            continue

    combined = PIL.Image.fromarray(combined)
    return output_masks, combined


def best_sam3_mask(masks: list[dict]) -> dict:

    scored = [m for m in masks if m.get("score") is not None]
    if not scored:
        return masks[0]
    return max(scored, key=lambda m: m["score"])
