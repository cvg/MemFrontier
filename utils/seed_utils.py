import os
import random

import numpy as np


def seed_everything(seed) -> "int | None":
    if seed is None:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    import vlm.client as _vlm_client
    _vlm_client.REQUEST_SEED = seed
    print(f"[seed] python/numpy/torch + local VLM requests seeded with {seed}")
    return seed
