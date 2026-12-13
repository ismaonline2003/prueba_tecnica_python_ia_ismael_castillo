import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from PIL import Image

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

# Import project configuration
from config import (
    BRAND_BASE_PROMPT,
    COMPANY_LOGO_INSTRUCTION,
    COMPANY_LOGO_PATH,
    FORMATS,
    IMAGE_SIZE,
    MODEL_ID,
    OUTPUT_DIR,
)

# Structured and readable logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kora_generator")

# Exponential backoff parameters
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0
BACKOFF_FACTOR = 2.0


def load_and_validate_env() -> str:
    """Loads environment variables and validates the presence of GEMINI_API_KEY.

    Raises:
        ValueError: If GEMINI_API_KEY is not configured in the environment.

    Returns:
        str: The validated API key.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or not api_key.strip():
        logger.error(
            "Missing 'GEMINI_API_KEY' environment variable. "
            "Please copy '.env.example' to '.env' and set your Google Gemini API key."
        )
        raise ValueError("GEMINI_API_KEY not found in environment variables.")
    return api_key.strip()


def load_company_logo(logo_path: Path) -> Optional[bytes]:
    """Loads raw bytes of the official company logo if it exists.

    Args:
        logo_path: Path to the logo image file.

    Returns:
        bytes or None if the file does not exist or cannot be read.
    """
    if not logo_path.exists():
        logger.warning(
            "Company logo not found at '%s'. "
            "Generation will proceed using text description only.",
            logo_path,
        )
        return None

    try:
        data = logo_path.read_bytes()
        logger.info(
            "Official company logo loaded successfully: '%s' (%d bytes).",
            logo_path.name,
            len(data),
        )
        return data
    except Exception as exc:
        logger.warning(
            "Could not read company logo '%s': %s. Continuing without it.",
            logo_path,
            exc,
        )
        return None


def generate_image_with_retry(
    client: Any,
    types_module: Any,
    contents: List[Any],
    aspect_ratio: str,
    image_size: str,
    format_slug: str,
) -> bytes:
    """Calls Gemini API to generate an image with exponential backoff retries.

    Args:
        client: Initialized Google GenAI client.
        types_module: types module from google.genai.
        contents: List of contents (text prompt and official company logo).
        aspect_ratio: Aspect ratio ("1:1", "16:9", "9:16").
        image_size: Target image size ("1K", etc.).
        format_slug: Format identifier slug for logging.

    Returns:
        bytes: Raw generated image bytes.

    Raises:
        RuntimeError: If image generation fails after exhausting all retries.
    """
    attempt = 0
    backoff = INITIAL_BACKOFF_SECONDS

    config = types_module.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types_module.ImageConfig(
            aspect_ratio=aspect_ratio,
            image_size=image_size,
        ),
    )

    last_error: Optional[Exception] = None

    while attempt < MAX_RETRIES:
        attempt += 1
        try:
            logger.info(
                "[%s] Sending request to model '%s' (attempt %d/%d, aspect_ratio=%s)...",
                format_slug,
                MODEL_ID,
                attempt,
                MAX_RETRIES,
                aspect_ratio,
            )

            response = client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=config,
            )

            # Extract generated image bytes from response
            image_bytes: Optional[bytes] = None
            if response.candidates:
                for candidate in response.candidates:
                    if candidate.content and candidate.content.parts:
                        for part in candidate.content.parts:
                            if part.inline_data and part.inline_data.data:
                                image_bytes = part.inline_data.data
                                break
                    if image_bytes:
                        break

            if not image_bytes:
                raise RuntimeError(
                    f"API did not return valid image data for '{format_slug}'."
                )

            logger.info(
                "[%s] Image generated successfully (%d bytes received).",
                format_slug,
                len(image_bytes),
            )
            return image_bytes

        except Exception as exc:
            last_error = exc
            logger.warning(
                "[%s] Error on attempt %d/%d: %s",
                format_slug,
                attempt,
                MAX_RETRIES,
                exc,
            )
            if attempt < MAX_RETRIES:
                logger.info(
                    "[%s] Waiting %.1fs before retry (exponential backoff)...",
                    format_slug,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= BACKOFF_FACTOR

    raise RuntimeError(
        f"All {MAX_RETRIES} attempts failed for format '{format_slug}'. "
        f"Last error: {last_error}"
    )


def process_and_save_image(raw_bytes: bytes, destination_path: Path) -> Dict[str, Any]:
    """Validates image bytes with Pillow and saves image as standardized PNG.

    Args:
        raw_bytes: Binary image data received from API.
        destination_path: Target path to save the .png file.

    Returns:
        dict: Metadata of the saved image (width, height, format, size_bytes).
    """
    image = Image.open(io.BytesIO(raw_bytes))
    image.verify()  # Validate byte integrity

    # Reopen image for operations after verify() as per Pillow specification
    image = Image.open(io.BytesIO(raw_bytes))
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert and save explicitly as PNG
    image.save(destination_path, format="PNG")
    logger.info(
        "File saved successfully: '%s' [%dx%d, PNG]",
        destination_path.name,
        image.width,
        image.height,
    )

    return {
        "width": image.width,
        "height": image.height,
        "format": "PNG",
        "file_size_bytes": destination_path.stat().st_size,
    }


def write_manifest(manifest_path: Path, manifest_data: Dict[str, Any]) -> None:
    """Writes the JSON manifest file with full execution traceability.

    Args:
        manifest_path: Path to the output JSON file.
        manifest_data: Dictionary containing execution metadata.
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as file_out:
        json.dump(manifest_data, file_out, indent=2, ensure_ascii=False)
    logger.info("Manifest created successfully at: '%s'", manifest_path.name)


def main() -> int:
    """Main CLI execution flow."""
    logger.info("=== Starting Kora Café Promotional Generator ===")

    # 1. Validate environment
    try:
        api_key = load_and_validate_env()
    except ValueError as exc:
        logger.critical(str(exc))
        return 1

    # 2. Initialize Google GenAI SDK client
    if genai is None or types is None:
        logger.critical(
            "Package 'google-genai' is not installed. "
            "Run: pip install -r requirements.txt"
        )
        return 1

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        logger.critical("Error initializing Google GenAI client: %s", exc)
        return 1

    # 3. Setup directories and execution timestamp
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 4. Load official company logo
    company_logo_bytes = load_company_logo(COMPANY_LOGO_PATH)
    manifest_records: List[Dict[str, Any]] = []
    success_count = 0
    failure_count = 0

    # 5. Iterate over required formats (1:1, 16:9, 9:16)
    for fmt in FORMATS:
        slug = fmt["slug"]
        aspect_ratio = fmt["aspect_ratio"]
        layout_instruction = fmt["layout_instruction"]

        full_prompt = (
            f"{BRAND_BASE_PROMPT}\n\n"
            f"LAYOUT INSTRUCTION: {layout_instruction}\n\n"
            f"COMPANY LOGO INSTRUCTION: {COMPANY_LOGO_INSTRUCTION}"
        )

        output_file_name = f"kora_{slug}_{run_timestamp}.png"
        output_file_path = OUTPUT_DIR / output_file_name

        record: Dict[str, Any] = {
            "slug": slug,
            "aspect_ratio": aspect_ratio,
            "layout_instruction": layout_instruction,
            "full_prompt": full_prompt,
            "output_path": str(output_file_path),
            "status": "pending",
            "timestamp": datetime.now().isoformat(),
        }

        # Build multimodal contents for API (official company logo + prompt)
        contents: List[Any] = []
        if company_logo_bytes:
            contents.append(
                types.Part.from_bytes(data=company_logo_bytes, mime_type="image/jpeg")
            )
        contents.append(full_prompt)

        try:
            raw_image_data = generate_image_with_retry(
                client=client,
                types_module=types,
                contents=contents,
                aspect_ratio=aspect_ratio,
                image_size=IMAGE_SIZE,
                format_slug=slug,
            )

            metadata = process_and_save_image(raw_image_data, output_file_path)
            record["status"] = "success"
            record["metadata"] = metadata
            success_count += 1

        except Exception as exc:
            logger.error(
                "[%s] Format generation failed: %s",
                slug,
                exc,
            )
            record["status"] = "error"
            record["error_message"] = str(exc)
            failure_count += 1

        manifest_records.append(record)

    # 6. Write execution traceability manifest
    manifest_filename = f"manifest_{run_timestamp}.json"
    manifest_filepath = OUTPUT_DIR / manifest_filename
    manifest_data = {
        "project": "Kora Café de Altura - Automated Promotional Assets",
        "model_id": MODEL_ID,
        "run_timestamp": run_timestamp,
        "total_requested": len(FORMATS),
        "total_success": success_count,
        "total_failures": failure_count,
        "has_company_logo": company_logo_bytes is not None,
        "formats": manifest_records,
    }

    write_manifest(manifest_filepath, manifest_data)

    logger.info("=== Execution Summary ===")
    logger.info(
        "Total processed: %d | Successful: %d | Failed: %d",
        len(FORMATS),
        success_count,
        failure_count,
    )
    logger.info("Manifest saved at: %s", manifest_filepath)

    return 0 if failure_count == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
