"""Configuration module for the Kora Café promotional image generator.

Defines model constants, paths, brand prompts, and output formats.
"""

import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Base directories and company logo path
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
COMPANY_LOGO_PATH = BASE_DIR / "logo.jpeg"

# Generation model configuration (retrieved from environment with fallbacks)
MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-3.1-flash-image")
IMAGE_SIZE = os.getenv("GEMINI_IMAGE_SIZE", "1K")
PROMPT_LANGUAGE = os.getenv("PROMPT_LANGUAGE", "Spanish")

# Brand base prompt
BRAND_BASE_PROMPT = (
    "Commercial advertisement photograph of 'Kora Café de Altura' premium coffee. "
    "A clean, matte cream stand-up coffee pouch with minimalist terracotta typography reading 'Kora Café'. "
    "Surrounded by freshly roasted whole coffee beans scattered artfully on natural warm travertine stone. "
    "Warm morning sunlight with soft golden highlights and gentle cinematic shadows. "
    "Earthy Mediterranean morning palette, luxury coffee packaging aesthetic, ultra-sharp focus. "
    f"Any visible text, copy, labels, slogans or typography on or around the product must strictly be in {PROMPT_LANGUAGE}."
)

# Brand instruction for the official company logo
COMPANY_LOGO_INSTRUCTION = (
    "Incorporate the attached official company logo ('Kora Café') into the generated image, "
    "ensuring the exact typography, iconography, and terracotta brand identity from the logo are faithfully represented on the packaging."
)

# Simplified layout prompts by format
PROMPT_1_1 = "Centered shot of coffee pouch, balanced margins for Instagram square feed."
PROMPT_16_9 = "Coffee pouch placed on right side, generous negative space on left for web banner."
PROMPT_9_16 = "Coffee pouch placed in lower-middle area, clear upper space for mobile story."

# Required output formats
FORMATS: List[Dict[str, Any]] = [
    {
        "slug": "feed_square",
        "aspect_ratio": "1:1",
        "layout_instruction": PROMPT_1_1,
    },
    {
        "slug": "web_banner",
        "aspect_ratio": "16:9",
        "layout_instruction": PROMPT_16_9,
    },
    {
        "slug": "story_vertical",
        "aspect_ratio": "9:16",
        "layout_instruction": PROMPT_9_16,
    },
]
