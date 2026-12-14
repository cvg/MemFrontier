# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import base64
import os
import random
import socket
import time
import traceback
from typing import Any

import numpy as np
import requests
from flask import Flask, jsonify, request


class ServerMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def process_payload(self, payload: dict) -> dict:
        raise NotImplementedError


_ND_TAG = "__ndarray__"


def encode_arrays(obj: Any) -> Any:
    """Recursively replace ndarrays with their tagged base64 form"""
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            packed = np.packbits(obj.ravel())
            return {_ND_TAG: "bits", "shape": list(obj.shape),
                    "data": base64.b64encode(packed.tobytes()).decode("ascii")}
        arr = np.ascontiguousarray(obj)
        return {_ND_TAG: arr.dtype.str, "shape": list(arr.shape),
                "data": base64.b64encode(arr.tobytes()).decode("ascii")}
    if isinstance(obj, dict):
        return {k: encode_arrays(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode_arrays(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def decode_arrays(obj: Any) -> Any:
    if isinstance(obj, dict):
        if _ND_TAG in obj:
            shape = tuple(int(d) for d in obj["shape"])
            raw = base64.b64decode(obj["data"])
            if obj[_ND_TAG] == "bits":
                n = int(np.prod(shape))
                bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=n)
                return bits.astype(bool).reshape(shape)
            return np.frombuffer(raw, dtype=np.dtype(obj[_ND_TAG])).reshape(shape).copy()
        return {k: decode_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode_arrays(v) for v in obj]
    return obj


def host_agent(model: Any, name: str, port: int = 5000) -> None:
    """
    Hosts a model as a REST API using Flask.
    """
    app = Flask(__name__)

    @app.route(f"/{name}", methods=["POST"])
    def process_request() -> Any:
        try:
            payload = decode_arrays(request.json)
            result = model.process_payload(payload)
            return jsonify(encode_arrays(result))
        except Exception as e:
            # Report the real error to the client instead of Flask's generic 500 page
            traceback.print_exc()
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500

    app.run(host="localhost", port=port)


CONNECT_WAIT = 60.0
CONNECT_RETRY = 2.0 
SERVER_ERROR_RETRIES = 2
SERVER_ERROR_RETRY = 5.0

class ServerRequestError(RuntimeError):
    """The server answered the request with an error."""


def send_request(url: str, **kwargs: Any) -> dict:
    for attempt in range(SERVER_ERROR_RETRIES + 1):
        try:
            return _send_request(url, **kwargs)
        except ServerRequestError as e:
            if not getattr(e, "retryable", False) or attempt == SERVER_ERROR_RETRIES:
                raise
            print(f"{e}. Retrying in {SERVER_ERROR_RETRY:.0f} s "
                  f"({attempt + 1}/{SERVER_ERROR_RETRIES})...")
            time.sleep(SERVER_ERROR_RETRY)


def _error_detail(resp: "requests.Response") -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and "error" in body:
            return str(body["error"])
    except ValueError:
        pass
    text = " ".join(resp.text.split())
    return text[:500] if text else resp.reason


def _post(url: str, payload: Any) -> dict:
    headers = {"Content-Type": "application/json"}
    start_time = time.time()
    announced = False
    while True:
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(10, 100000))
        except requests.exceptions.ConnectionError as e:
            waited = time.time() - start_time
            if waited > CONNECT_WAIT:
                raise SystemExit(
                    f"Cannot reach the server at {url} after {waited:.0f} s ({e}). "
                    "Is it running? Start it and rerun."
                ) from e
            if not announced:
                print(f"Cannot reach the server at {url}; retrying for up to "
                      f"{CONNECT_WAIT:.0f} s...")
                announced = True
            time.sleep(CONNECT_RETRY)
            continue
        if resp.status_code == 200:
            return decode_arrays(resp.json())
        err = ServerRequestError(
            f"{url} answered HTTP {resp.status_code}: {_error_detail(resp)}")
        err.retryable = resp.status_code >= 500
        raise err


def _resolve_lockfiles_dir() -> str:
    scratch = os.environ.get("SCRATCH")
    if scratch and os.path.isdir(scratch):
        repo_name = os.path.basename(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(scratch, repo_name, "lockfiles")
    return "lockfiles"


_LOCKFILES_DIR = _resolve_lockfiles_dir()


def _send_request(url: str, **kwargs: Any) -> dict:
    lockfiles_dir = _LOCKFILES_DIR
    os.makedirs(lockfiles_dir, exist_ok=True)
    filename = url.replace("/", "_").replace(":", "_") + ".lock"
    filename = filename.replace("localhost", socket.gethostname())
    filename = os.path.join(lockfiles_dir, filename)
    try:
        while True:
            # Use a while loop to wait until this filename does not exist
            while os.path.exists(filename):
                time.sleep(0.01)

                try:
                    # If the file was last modified more than 120 seconds ago, delete it
                    if time.time() - os.path.getmtime(filename) > 120:
                        os.remove(filename)
                except FileNotFoundError:
                    pass

            rand_str = str(random.randint(0, 1000000))

            with open(filename, "w") as f:
                f.write(rand_str)
            time.sleep(0.01)
            try:
                with open(filename, "r") as f:
                    if f.read() == rand_str:
                        break
            except FileNotFoundError:
                pass

        return _post(url, encode_arrays(kwargs))
    finally:
        try:
            os.remove(filename)
        except FileNotFoundError:
            pass
