from enum import Enum


class SegmentationModel(Enum):
    SAM3 = "sam3"


class VLMModel(Enum):
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_LITE = "gemini-2.5-flash-lite"
    GEMINI_3_1_FLASH_LITE = "gemini-3.1-flash-lite"
    GEMMA_4_E2B_LOCAL = "gemma-4-E2B-it-local"
    GEMMA_4_E4B_LOCAL = "gemma-4-E4B-it-local"
    QWEN3_5_2B_LOCAL = "qwen3.5-2b-local"
    QWEN3_5_4B_LOCAL = "qwen3.5-4b-local"
    QWEN3_5_9B_LOCAL = "qwen3.5-9b-local"
    QWEN3_VL_2B_LOCAL = "qwen3-vl-2b-instruct-local"
    QWEN3_VL_4B_LOCAL = "qwen3-vl-4b-instruct-local"
    QWEN3_VL_8B_LOCAL = "qwen3-vl-8b-instruct-local"
    GPT_4O = "gpt-4o"
    GPT_5_4 = "gpt-5.4"
    GPT_5_5 = "gpt-5.5"


def is_openai_api(model: VLMModel):
    return model in [
        VLMModel.GPT_4O,
        VLMModel.GPT_5_4,
        VLMModel.GPT_5_5,
    ]


def is_google_api(model: VLMModel):
    return model in [
        VLMModel.GEMINI_2_5_FLASH,
        VLMModel.GEMINI_2_5_LITE,
        VLMModel.GEMINI_3_1_FLASH_LITE,
    ]
