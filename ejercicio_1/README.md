# Exercise 1: Automated Promotional Image Generator

Python 3.11+ script designed to programmatically generate promotional advertising assets for the fictional brand **"Kora Café de Altura"** using the official Google Gemini API SDK (`google-genai`).

---

## Overview

The tool generates promotional assets in three required aspect ratios (`1:1`, `16:9`, and `9:16`) while ensuring brand consistency. It incorporates the official company logo (`logo.jpeg`) as a multimodal input alongside tailored visual and spatial composition prompts, and outputs high-resolution standardized PNG images and an execution manifest.

---

## Project Structure

```text
ejercicio_1/
├── .dockerignore                                      # Patterns excluded from Docker build context
├── .env.example                                       # Template for required environment variables
├── .gitignore                                         # Git exclusions (.env, .venv, output contents)
├── Dockerfile                                         # Container image definition (Python 3.11-slim)
├── docker-compose.yml                                 # Service definition with volume mounting
├── requirements.txt                                   # Python dependencies
├── config.py                                          # Configuration: model ID, image size, prompts & formats
├── main.py                                            # Main CLI execution script with retries and logging
├── logo.jpeg                                          # Official company logo (Kora Café)
└── output/                                            # Destination folder for generated assets (auto-created)
    ├── .gitkeep                                       # Preserves folder in Git
    ├── kora_feed_square_<timestamp>.png               # 1:1 format (Square feed)
    ├── kora_web_banner_<timestamp>.png                # 16:9 format (Horizontal banner)
    ├── kora_story_vertical_<timestamp>.png            # 9:16 format (Vertical story/reel)
    └── manifest_<timestamp>.json                      # Execution traceability and metadata
```

---

## Prerequisites

- **Python 3.11+** (for local execution) or **Docker / Docker Compose** (for containerized execution).
- A valid **Google Gemini API Key** (`GEMINI_API_KEY`).

---

## Configuration

1. Create a `.env` file by copying the template:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and set your configuration parameters:
   ```dotenv
   # Google Gemini API Key (Required)
   GEMINI_API_KEY=your_gemini_api_key_here

   # Image generation model (Optional, default: gemini-3.1-flash-image)
   GEMINI_MODEL_ID=gemini-3.1-flash-image

   # Generated image size/resolution (Optional, default: 1K)
   GEMINI_IMAGE_SIZE=1K

   # Language for any visible text/labels in generated images (Optional, default: Spanish)
   PROMPT_LANGUAGE=Spanish
   ```

---

## Execution Instructions

### Option 1: Local Python Environment (Recommended for direct development)

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the generator:**
   ```bash
   python3 main.py
   ```

---

### Option 2: Docker Compose (Recommended for isolated execution)

Ensure your `.env` file is present in the `ejercicio_1` directory, then run:

```bash
docker compose up --build
```

- Images and the execution manifest are automatically saved to `./output` on your host machine via volume binding.
- To clean up container resources afterwards:
  ```bash
  docker compose down
  ```

---

### Option 3: Docker CLI directly

```bash
docker build -t kora-promo-gen .
docker run --rm --env-file .env -v "$(pwd)/output:/app/output" kora-promo-gen
```

---

## Output Assets & Specifications

The script produces three images and one traceability report in `output/`:

| Aspect Ratio | Format Slug | Intended Channel | Composition Description |
| :---: | :---: | :---: | :--- |
| **1:1** | `feed_square` | Instagram / Social Feed | Centered pouch shot with balanced margins and coffee beans around base. |
| **16:9** | `web_banner` | Web Banner / Header | Pouch positioned on right third, ample negative space on left for text overlay. |
| **9:16** | `story_vertical` | Stories / Reels / TikTok | Pouch placed in lower-middle area, clear upper space for mobile UI headlines. |

### Manifest (`manifest_<timestamp>.json`)
Every run generates a structured JSON audit file tracking:
- Target model and run timestamp.
- Total requested, succeeded, and failed generations.
- Confirmation whether the official company logo was supplied as multimodal input.
- Per-format details: full prompt, layout instruction, output file path, dimensions ($Width \times Height$), file size in bytes, and execution status (`success` or `error`).

---

## Core Features & Resilience

- **Official Company Logo as Multimodal Input:** Injects `logo.jpeg` as raw image bytes (`types.Part.from_bytes`) directly into the Gemini request alongside the prompt to preserve branding, packaging aesthetics, and typography faithfully across all aspect ratios.
- **Exponential Backoff Retries:** Automatically retries up to 3 times (delays of 2s, 4s, and 8s) if rate limits (HTTP 429) or transient network errors occur.
- **Fault Isolation:** If a specific format encounters an issue, the error is recorded in the manifest without interrupting the remaining formats.
- **Image Validation:** Uses Pillow (`PIL`) to verify byte integrity before saving standard PNG files to disk.
