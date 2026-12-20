import io
import json
import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageOps

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")

DEFAULT_IMAGE = os.path.join(os.path.dirname(__file__), "samples", "rename.jpeg")
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

MODELS = ["gemini-2.5-flash", "gemini-flash-latest"]
CONFIDENCE_THRESHOLD = 0.8

PROMPT = """You are a medical prescription extraction assistant.
Extract medications from this prescription image into JSON ONLY using this exact schema:
{
  "raw_text": "full text visible in the prescription",
  "medications": [
    {
      "medicine_name": {"value": "string or null", "confidence": 0.0},
      "strength": {"value": "string or null", "confidence": 0.0},
      "dose": {"value": "string or null", "confidence": 0.0},
      "frequency": {"value": "string or null", "confidence": 0.0},
      "duration": {"value": "string or null", "confidence": 0.0},
      "instructions": {"value": "string or null", "confidence": 0.0}
    }
  ],
  "warnings": ["any unreadable parts or image quality issues"]
}

Rules:
- Confidence must be a float between 0.0 and 1.0.
- NEVER guess, invent, or autocomplete a medicine name, strength, dose, frequency, or duration.
- If a field is missing or unreadable, set "value" to null and "confidence" to 0.0.
"""


def load_and_prepare_image(path: str) -> bytes:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((1600, 1600))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def apply_review_flags(data: dict) -> dict:
    """Enforce needs_review=True when value is missing or confidence < threshold."""
    fields = ["medicine_name", "strength", "dose", "frequency", "duration", "instructions"]
    for med in data.get("medications", []):
        for field in fields:
            entry = med.get(field) or {"value": None, "confidence": 0.0}
            val = entry.get("value")
            conf = float(entry.get("confidence") or 0.0)
            entry["confidence"] = round(max(0.0, min(1.0, conf)), 2)
            entry["needs_review"] = (val is None) or (str(val).strip() == "") or (entry["confidence"] < CONFIDENCE_THRESHOLD)
            med[field] = entry
    data["status"] = "review_required"
    return data


def main() -> None:
    image_bytes = load_and_prepare_image(IMAGE_PATH)
    client = genai.Client(api_key=API_KEY)

    for model in MODELS:
        try:
            print(f"Trying model: {model}", file=sys.stderr)
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0,
                ),
            )
            parsed = json.loads(resp.text)
            result = apply_review_flags(parsed)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        except Exception as e:
            print(f"Failed ({model}): {str(e)[:200]}", file=sys.stderr)

    raise RuntimeError("All configured Gemini models failed.")


if __name__ == "__main__":
    main()
