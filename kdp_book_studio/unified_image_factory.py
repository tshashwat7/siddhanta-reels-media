#!/usr/bin/env python3
"""Unified $0 Image Asset Factory — Coloring Books, Kids Storybooks & Lofi Visuals.

Supports:
  - Coloring books (flat pastel + thick ink -> B&W PNG + matching color_ref JPG)
  - Kids storybooks (advanced_story / standard_story with locked character_sheet)
  - Lofi visuals (lofi_story_arc, lofi_scene_full, lofi_bg_zero_humans in 16:9, 9:16, or 1:1)
  - Curated banks (animal_books_20.json, lofi_recipes_bank.json, lofi_story_arcs.json)
  - Multi-day batching (--batch-range + --plan-file) for heavy commercial-safe
    models (Leonardo Phoenix 1.0, Lucid Origin) inside 10,000 free Neurons/day.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
import yaml
from PIL import Image, ImageFilter, ImageOps

# ── Export & Generation Resolutions ──────────────────────────────────────────
TRIM_SPECS: dict[str, dict[str, Any]] = {
    "8.5x8.5":     {"gen": (1024, 1024), "export": (2588, 2625), "dpi": (300, 300), "is_lofi": False},
    "8.25x8.25":   {"gen": (1024, 1024), "export": (2513, 2550), "dpi": (300, 300), "is_lofi": False},
    "8.5x11":      {"gen": (768, 1024),  "export": (2588, 3375), "dpi": (300, 300), "is_lofi": False},
    "8x10":        {"gen": (768, 1024),  "export": (2438, 3075), "dpi": (300, 300), "is_lofi": False},
    "7x10":        {"gen": (768, 1024),  "export": (2138, 3075), "dpi": (300, 300), "is_lofi": False},
    "6x9":         {"gen": (768, 1024),  "export": (1838, 2775), "dpi": (300, 300), "is_lofi": False},
    "16x9_1080p":  {"gen": (1024, 576),  "export": (1920, 1080), "dpi": (96, 96),   "is_lofi": True},
    "9x16_shorts": {"gen": (576, 1024),  "export": (1080, 1920), "dpi": (96, 96),   "is_lofi": True},
    "1x1_cover":   {"gen": (1024, 1024), "export": (1080, 1080), "dpi": (96, 96),   "is_lofi": True},
}

# ── Style & Negative Prompt Presets ──────────────────────────────────────────
STYLE_PRESETS: dict[str, str] = {
    "coloring_book": (
        "Simple kids cartoon illustration with very thick solid black ink outlines and bright flat pastel fill colors, "
        "pure solid white background, zero shading, no gradients, no dark shadows, no black fills, "
        "full body clearly visible, simple large shapes, centered with clean white margin, no text, no watermark"
    ),
    "advanced_story": (
        "Warm children's picture book illustration, soft watercolor and gouache textures, expressive friendly characters, "
        "rich cohesive storybook lighting, clean edges, no text, no letters, no watermark, no border"
    ),
    "standard_story": (
        "Bright cheerful children's storybook illustration, clean vector-gouache hybrid style, "
        "friendly proportions, warm inviting colors, no text, no letters, no watermark"
    ),
    "lofi_bg_zero_humans": (
        "Lofi Girl and Chillhop YouTube aesthetic 2D illustration, wide environmental shot, "
        "warm glowing amber desk lamp and soft fairy lights contrasting with deep indigo twilight or rainy night sky, "
        "lush potted plants, cozy detailed room or scenery, soft pastel shadows, "
        "STRICTLY ZERO HUMANS, no people, no characters, no text, no watermark"
    ),
    "lofi_scene_full": (
        "Wide-angle establishing 2D anime illustration in Studio Ghibli and Chillhop Lo-Fi style, "
        "richly detailed cozy architecture and environment filling 80% of the frame, small full-body character nestled naturally in the space, "
        "warm glowing amber lamp or fireplace light contrasting with deep indigo twilight or rainy night sky through large windows, "
        "warm wood textures, rugs, potted plants, stacked books, soft painterly shading, no text, no letters, no watermark"
    ),
    "lofi_story_arc": (
        "Wide-angle establishing 2D anime illustration in Studio Ghibli and Chillhop Lo-Fi style, "
        "richly detailed cozy architecture and environment filling 80% of the frame, small full-body subject nestled naturally in the lower center or side of the wide room, "
        "warm glowing amber lamp or fireplace light contrasting with deep indigo twilight or rainy night sky through large windows, "
        "warm wood textures, patterned rugs, potted plants, stacked books, soft painterly shading, gentle nostalgic lo-fi color grading, "
        "no text, no letters, no watermark, no border"
    ),
}

NEGATIVE_PRESETS: dict[str, str] = {
    "coloring_book": (
        "extra legs, extra limbs, extra wings, four wings, two beaks, split tail, two tails, "
        "fused body, missing eyes, human baby, human person, shading, gradients, realistic fur, "
        "dark background, gray background, text, letters, watermark, signature, border, frame"
    ),
    "advanced_story": (
        "text, letters, watermark, logo, signature, border, frame, extra fingers, deformed hands, "
        "extra limbs, fused bodies, distorted face, cross-eyed, scary, dark horror, 3D CGI, blurry"
    ),
    "standard_story": (
        "text, letters, watermark, logo, signature, border, frame, extra fingers, deformed hands, "
        "extra limbs, distorted face, blurry, low quality, photorealistic"
    ),
    "lofi_bg_zero_humans": (
        "people, human, girl, boy, person, face, hands, silhouette of person, crowd, "
        "bright midday sun, harsh daylight, text, letters, watermark, logo, signature, blurry, photorealistic 3D"
    ),
    "lofi_scene_full": (
        "close-up, medium shot, portrait, upper body shot, waist-up shot, cropped legs, double headphones, two headphones, "
        "office suit, button-down shirt, corporate clothes, bright midday sun, "
        "extra fingers, deformed hands, distorted face, crowd, "
        "text, letters, watermark, logo, signature, blurry, low quality, 3D CGI"
    ),
    "lofi_story_arc": (
        "close-up, medium shot, portrait, upper body shot, waist-up shot, cropped legs, zoomed in, double headphones, two headphones, "
        "office suit, button-down shirt, corporate clothes, leather belt, bright midday sun, harsh daylight, "
        "extra fingers, deformed hands, tangled arms, fused bodies, distorted face, gender swap, outfit change, "
        "crowd, extra people, text, letters, watermark, logo, signature, blurry, low quality, 3D CGI"
    ),
}


def _cf_creds() -> tuple[str, str]:
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not acc or not tok:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")
    return acc, tok


def deterministic_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 2147483647


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "asset_pack"


def load_bank_entry(bank_id: str, banks_dir: Path) -> dict[str, Any]:
    """Search animal_books_20.json and lofi_recipes_bank.json for bank_id."""
    candidates = [
        banks_dir / "animal_books_20.json",
        banks_dir / "lofi_recipes_bank.json",
    ]
    available: list[str] = []
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if bank_id in data:
                return data[bank_id]
            available.extend(data.keys())
    raise ValueError(f"Unknown --bank-id '{bank_id}'. Checked {banks_dir}; found {len(available)} presets.")


def load_story_preset(preset_id: str, banks_dir: Path) -> dict[str, Any]:
    """Load a baked-in solo or couple Lofi story arc from lofi_story_arcs.json."""
    path = banks_dir / "lofi_story_arcs.json"
    if not path.is_file():
        raise FileNotFoundError(f"Lofi story arc bank not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if preset_id not in data:
        raise ValueError(f"Unknown --story-preset '{preset_id}'. Available: {list(data.keys())}")
    return data[preset_id]


def parse_trim_and_count(raw: str, is_lofi: bool) -> tuple[str, int]:
    """Parse '8.5x8.5 | 24', '16x9_1080p | 8', '9x16_shorts | 6', or '1x1_cover | 4'."""
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    trim = "16x9_1080p" if is_lofi else "8.5x8.5"
    count = 8 if is_lofi else 24
    for p in parts:
        if p in TRIM_SPECS:
            trim = p
        elif p.isdigit():
            count = int(p)
    if is_lofi and not TRIM_SPECS[trim]["is_lofi"]:
        trim = "16x9_1080p"
    return trim, max(1, min(40, count))


def parse_batch_range(raw: str, total: int) -> tuple[int, int]:
    """Parse '1-4', '5-8', 'all', '0' (plan-only), or single index '7' into (start, end)."""
    s = raw.strip().lower()
    if s in ("0", "none", ""):
        return 1, 0
    if s == "all":
        return 1, total
    if "-" in s:
        a, b = s.split("-", 1)
        start = max(1, int(a.strip()))
        end = min(total, int(b.strip()))
        return start, end
    idx = max(1, min(total, int(s)))
    return idx, idx


# ── Stage 0: Unified Master Plan Generator ───────────────────────────────────
def call_llm_plan(
    mode: str,
    topic: str,
    age_group: str,
    total_items: int,
    subjects: list[str] | None = None,
    character_hint: str = "",
) -> dict[str, Any]:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    if mode == "coloring_book":
        sys_prompt = (
            "You are a children's KDP coloring book art director. Return ONLY valid JSON:\n"
            '{"title": "...", "subtitle": "...", "cover_front_prompt": "...", "cover_back_prompt": "...", '
            '"pages": [{"page": 1, "text": "short 3-6 word title", "visual_prompt": "..."}]}\n'
            "STRICT RULES:\n"
            "1. Every page features ONE distinct animal/object in a simple FULL-BODY standing or sitting pose on flat ground.\n"
            "2. For birds, ALWAYS specify 'two wings neatly folded at its sides'—NEVER raised or flapping wings.\n"
            "3. Explicitly state accurate anatomy (e.g., 'four legs, one tail' or 'two folded wings, two feet').\n"
            "4. NEVER use the word 'baby' alone (always name the species, e.g., 'young calf', 'little piglet').\n"
            "5. Cover prompts should describe vibrant full-color children's book covers with clean space at top for title."
        )
    elif mode in ("advanced_story", "standard_story"):
        sys_prompt = (
            "You are an award-winning children's picture book author and illustrator. Return ONLY valid JSON:\n"
            '{"title": "...", "subtitle": "...", "character_sheet": {"main": "..."}, '
            '"cover_front_prompt": "...", "cover_back_prompt": "...", '
            '"pages": [{"page": 1, "text": "2-3 warm kid-friendly sentences", "visual_prompt": "..."}]}\n'
            "STRICT RULES:\n"
            "1. Define a crystal-clear character_sheet (species/age, exact outfit colors, signature prop) and repeat that exact visual description in every visual_prompt.\n"
            "2. Keep each scene to 1-2 characters max in simple, hand-safe poses.\n"
            "3. Put the main subject and action in the FIRST 15 words of every visual_prompt.\n"
            "4. No text or speech bubbles inside any visual_prompt."
        )
    elif mode == "lofi_bg_zero_humans":
        sys_prompt = (
            "You are a Lofi Girl and Chillhop background art director. Return ONLY valid JSON:\n"
            '{"title": "...", "subtitle": "Cozy Lo-Fi Background Pack", '
            '"pages": [{"page": 1, "text": "short scene label (e.g. Rainy Monsoon Balcony)", "visual_prompt": "..."}]}\n'
            "STRICT RULES:\n"
            "1. Design distinct, atmospheric wide-shot anime environments (windows, balconies, cozy rooms, mountain cafes, starry terraces, rainy streets).\n"
            "2. STRICTLY ZERO HUMANS, people, or animals in any visual_prompt—depict only the cozy empty environment.\n"
            "3. Every visual_prompt MUST specify twilight, dusk, or rainy night moody lighting with warm amber lamp glow—NEVER bright midday sun."
        )
    elif mode == "lofi_story_arc":
        sys_prompt = (
            "You are a Studio Ghibli and Chillhop YouTube visual director. Return ONLY valid JSON:\n"
            '{"title": "...", "subtitle": "Cozy Lo-Fi Visual Story Arc", '
            '"character_sheet": {"lead": "explicit gender/age + cozy knitwear/hoodie for solo person OR both people in a couple"}, '
            '"pages": [{"page": 1, "text": "short 3-5 word scene beat label", "visual_prompt": "..."}]}\n'
            "STRICT RULES FOR 80% ENVIRONMENT / 20% CHARACTER LOFI FRAMING:\n"
            "1. ENVIRONMENT-FIRST ORDERING (CRITICAL): EVERY visual_prompt MUST begin with a 20-30 word wide-angle architectural/environmental description FIRST "
            "(e.g., 'Wide-angle interior establishing shot of a spacious cozy wooden attic cabin with exposed beams, glowing stone fireplace, large arched rainy window, sofa, rug, and warm table lamp...') "
            "BEFORE mentioning the character(s) so the cozy space fills 80% of the frame.\n"
            "2. SMALL FULL-BODY SUBJECT SECOND: Place the exact character_sheet description verbatim AFTER the room/setting, explicitly writing 'small in the lower center of the wide frame, full body visible' (or 'small on the side of the wide room, full body visible').\n"
            "3. character_sheet MUST start with EXPLICIT GENDER and cozy knitwear/hoodies (NO office clothes, NO button-down shirts, NO leather belts, and NEVER write 'headphones around neck').\n"
            "4. EVERY visual_prompt MUST explicitly state consistent twilight/evening/rainy-night lighting (warm amber lamp/firelight vs deep indigo night sky)—NEVER bright daytime sunshine.\n"
            "5. Relaxed natural poses only. For couples: sitting side-by-side on a rug/bench, walking side-by-side under a shared umbrella, or leaning shoulder-to-shoulder from behind. Zero text, zero crowds."
        )
    else:  # lofi_scene_full
        sys_prompt = (
            "You are a Lofi Girl and Chillhop YouTube art director. Return ONLY valid JSON:\n"
            '{"title": "...", "subtitle": "Cozy Lo-Fi Scene Pack", '
            '"pages": [{"page": 1, "text": "short mood label", "visual_prompt": "..."}]}\n'
            "STRICT RULES:\n"
            "1. Design cohesive wide-shot cozy Lofi scenes featuring one calm person (or cozy couple) in oversized knitwear/hoodies in side-profile or back-view.\n"
            "2. Emphasize warm amber lamp light contrasting with deep indigo twilight or rainy night sky, potted plants, books, and steaming mugs.\n"
            "3. Keep hands simple/relaxed and zero text in images."
        )

    char_block = f"\nLocked Character Sheet to use verbatim:\n{character_hint}\n" if character_hint else ""
    if subjects:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(subjects, 1))
        user_prompt = (
            f"Mode: {mode}\nTheme / Story Context: {topic}{char_block}\nTarget Age: {age_group}\n"
            f"Generate EXACTLY {len(subjects)} items matching this exact ordered list 1-to-1. "
            f"Do NOT skip, merge, reorder, or substitute any item:\n{numbered}"
        )
    else:
        user_prompt = (
            f"Mode: {mode}\nTheme / Story Arc Idea: {topic}{char_block}\nTarget Age: {age_group}\n"
            f"Generate EXACTLY {total_items} distinct, sequential items numbered 1 to {total_items}."
        )

    max_tokens = min(4096, max(2000, total_items * 120))
    payload = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.4,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=180)
    if not r.ok:
        raise RuntimeError(f"Cloudflare LLM HTTP {r.status_code}: {r.text[:600]}")

    resp = r.json().get("result", {}).get("response", "")
    if isinstance(resp, dict):
        plan = resp
    else:
        raw = str(resp).strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s == -1 or e == -1:
            raise RuntimeError(f"LLM did not return JSON:\n{raw[:500]}")
        plan = json.loads(raw[s : e + 1])

    if not plan.get("pages"):
        raise RuntimeError("LLM plan returned empty 'pages' list.")
    return plan


# ── Stage 1: Model-Aware Cloudflare Image Generator ──────────────────────────
def generate_image(
    prompt: str,
    width: int,
    height: int,
    negative_prompt: str = "",
    seed: int = 42,
    timeout: int = 180,
) -> bytes:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/leonardo/phoenix-1.0").strip()
    model_low = model.lower()
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}"}

    for attempt, backoff in enumerate((2, 5, 10), start=1):
        if "klein" in model_low:
            files = {
                "prompt": (None, prompt),
                "width": (None, str(width)),
                "height": (None, str(height)),
                "steps": (None, "4"),
            }
            r = requests.post(url, headers=headers, files=files, timeout=timeout)
        elif "schnell" in model_low:
            r = requests.post(url, headers=headers, json={"prompt": prompt, "steps": 6}, timeout=timeout)
        elif "phoenix" in model_low:
            payload: dict[str, Any] = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "num_steps": 25,
                "guidance": 4.5,
                "seed": seed,
            }
            if negative_prompt:
                payload["negative_prompt"] = negative_prompt
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        elif "lucid" in model_low:
            payload = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": 25,
                "guidance": 4.5,
                "seed": seed,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        else:
            payload = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": width,
                "height": height,
                "num_steps": 20,
                "guidance": 6.5,
                "seed": seed,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            if r.status_code == 429 and "daily free allocation" in r.text.lower():
                raise RuntimeError(f"Daily Cloudflare Neuron quota reached: {r.text[:400]}")
            print(f"   HTTP {r.status_code}; retrying in {backoff}s...", flush=True)
            time.sleep(backoff)
            continue
        if not r.ok:
            raise RuntimeError(f"Cloudflare Image HTTP {r.status_code}: {r.text[:600]}")
        break

    if "image/" in r.headers.get("content-type", ""):
        return r.content
    res = r.json().get("result", {})
    enc = res.get("image") or res.get("data")
    if isinstance(enc, list) and enc:
        enc = enc[0]
    if isinstance(enc, str) and enc.startswith("data:"):
        enc = enc.split(",", 1)[1]
    return base64.b64decode(enc)


# ── Stage 1B: Vision Critic (Optional, Auto-Accepts Meta License) ────────────
def _ensure_vision_license(url: str, headers: dict[str, str]) -> None:
    try:
        requests.post(url, headers=headers, json={"prompt": "agree"}, timeout=30)
    except Exception:
        pass


def audit_image(raw_bytes: bytes, mode: str, subject_desc: str, timeout: int = 60) -> tuple[bool, str]:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_VISION_MODEL", "@cf/meta/llama-3.2-11b-vision-instruct")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    with Image.open(BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    if mode == "coloring_book":
        check_rules = (
            "Set pass=false if:\n"
            "- Shows a human baby/person instead of an animal.\n"
            "- Extra legs/arms, 2 tails, split tail, 2 beaks, or 4 wings.\n"
            "- Missing face/eyes or detached body parts."
        )
    elif mode == "lofi_bg_zero_humans":
        check_rules = (
            "Set pass=false if:\n"
            "- Any human, person, girl, boy, or character appears in the image.\n"
            "- Any text, watermark, or severe visual distortion appears."
        )
    else:
        check_rules = (
            "Set pass=false if:\n"
            "- Deformed hands, extra limbs, extra heads, or severe face distortion.\n"
            "- Unwanted visible text, letters, or watermarks inside the illustration."
        )

    prompt = (
        f"Expected subject ({mode}): {subject_desc}\n"
        f"{check_rules}\n"
        'Reply ONLY with valid JSON: {"pass": true/false, "reason": "short reason"}'
    )
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 100,
        "temperature": 0.0,
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 403 and "agree" in r.text.lower():
            _ensure_vision_license(url, headers)
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if not r.ok:
            return True, f"vision_http_{r.status_code}"
        raw = str(r.json().get("result", {}).get("response", "")).strip()
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e != -1:
            data = json.loads(raw[s : e + 1])
            return bool(data.get("pass", True)), str(data.get("reason", ""))
    except Exception as exc:
        return True, f"vision_skipped:{exc}"
    return True, "ok"


# ── Post-Processing & Print/1080p Export ─────────────────────────────────────
def save_asset(
    raw_bytes: bytes,
    dest: Path,
    target_size: tuple[int, int],
    dpi: tuple[int, int],
    clean_line_art: bool = False,
    color_ref_dest: Path | None = None,
    as_png: bool = False,
) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, target_size, method=Image.Resampling.LANCZOS)

        if clean_line_art:
            if color_ref_dest:
                color_ref_dest.parent.mkdir(parents=True, exist_ok=True)
                im.save(color_ref_dest, format="JPEG", quality=92, dpi=dpi, optimize=True)
            gray = im.convert("L")
            bw = gray.point(lambda p: 0 if p < 115 else 255, mode="L")
            bw = (
                bw.filter(ImageFilter.MedianFilter(size=3))
                .point(lambda p: 255 if p > 128 else 0, mode="1")
                .convert("RGB")
            )
            bw.save(dest, format="PNG", dpi=dpi, optimize=True)
            return f"{bw.width}x{bw.height} PNG (B&W + Color Ref)"

        if as_png:
            im.save(dest, format="PNG", dpi=dpi, optimize=True)
            return f"{im.width}x{im.height} PNG"

        im.save(dest, format="JPEG", quality=95, subsampling=0, dpi=dpi, optimize=True)
        return f"{im.width}x{im.height} JPG ({dpi[0]} DPI)"


# ── Main CLI ─────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Unified $0 Image Asset Factory (Coloring / Story / Lofi)")
    parser.add_argument(
        "--mode",
        choices=[
            "coloring_book",
            "advanced_story",
            "standard_story",
            "lofi_story_arc",
            "lofi_scene_full",
            "lofi_bg_zero_humans",
        ],
        default="coloring_book",
    )
    parser.add_argument("--topic", type=str, default="")
    parser.add_argument("--story-preset", type=str, default="custom", help="Preset ID from lofi_story_arcs.json")
    parser.add_argument("--author", type=str, default="Little Spark Press")
    parser.add_argument("--age-group", type=str, default="4-8 years")
    parser.add_argument("--trim-and-count", type=str, default="8.5x8.5 | 24")
    parser.add_argument("--bank-id", type=str, default="none")
    parser.add_argument(
        "--banks-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "banks",
        help="Directory containing animal_books_20.json, lofi_recipes_bank.json, and lofi_story_arcs.json",
    )
    parser.add_argument("--subjects", type=str, default="")
    parser.add_argument("--plan-file", type=Path, default=None)
    parser.add_argument("--batch-range", type=str, default="1-4")
    parser.add_argument(
        "--run-options",
        choices=["interior_only", "interior_plus_audit", "covers_and_interior", "covers_only"],
        default="interior_only",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out_assets"))
    args = parser.parse_args()

    mode = args.mode
    bank_entry: dict[str, Any] | None = None
    if args.bank_id and args.bank_id != "none":
        bank_entry = load_bank_entry(args.bank_id, args.banks_dir)
        if args.bank_id.startswith("lofi_") and not mode.startswith("lofi_"):
            rec = bank_entry.get("recommended_mode", "lofi_scene_full")
            print(f"[Bank] Lofi preset '{args.bank_id}' selected -> auto-switching mode from '{mode}' to '{rec}'.", flush=True)
            mode = rec

    is_lofi = mode.startswith("lofi_")
    is_coloring = mode == "coloring_book"
    trim_size, default_total = parse_trim_and_count(args.trim_and_count, is_lofi=is_lofi)
    spec = TRIM_SPECS[trim_size]
    gen_size, export_size, dpi = spec["gen"], spec["export"], spec["dpi"]

    generate_covers = args.run_options in ("covers_and_interior", "covers_only")
    vision_audit = args.run_options == "interior_plus_audit"

    # 1. Reuse Day-1 plan.json OR build a new plan
    plan: dict[str, Any]
    if args.plan_file and args.plan_file.is_file():
        plan = json.loads(args.plan_file.read_text(encoding="utf-8"))
        meta_in = plan.get("_meta", {})
        if meta_in.get("mode"):
            mode = meta_in["mode"]
            is_lofi = mode.startswith("lofi_")
            is_coloring = mode == "coloring_book"
        if meta_in.get("trim_size") in TRIM_SPECS:
            trim_size = meta_in["trim_size"]
            spec = TRIM_SPECS[trim_size]
            gen_size, export_size, dpi = spec["gen"], spec["export"], spec["dpi"]
        print(f"[Plan] Reusing Day-1 plan.json ({len(plan.get('pages', []))} items, mode={mode}, trim={trim_size}) -> 0 LLM Neurons!", flush=True)
    else:
        topic = args.topic.strip()
        age_group = args.age_group
        character_hint = ""
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else []

        # Load baked-in solo/couple story preset ONLY when custom topic box is blank
        if not topic and args.story_preset and args.story_preset not in ("custom", "none"):
            arc_entry = load_story_preset(args.story_preset, args.banks_dir)
            topic = arc_entry["story_idea"]
            character_hint = arc_entry.get("character_sheet", "")
            print(f"[Story Preset] Loaded '{args.story_preset}' ({arc_entry.get('cast_type', 'solo')}): {arc_entry['title']}", flush=True)

        if bank_entry is not None:
            if mode == "lofi_story_arc":
                recipe_mood = f"{bank_entry['title']} — {bank_entry['topic']}"
                topic = f"{topic} (Musical mood: {recipe_mood})" if topic else f"Cohesive visual story arc for: {recipe_mood}"
                print(f"[Bank] Story Arc mode using recipe mood '{args.bank_id}': {bank_entry['title']}", flush=True)
            else:
                topic = topic or bank_entry["topic"]
                age_group = bank_entry.get("age_group", age_group)
                if not subjects:
                    subjects = list(bank_entry["subjects"])
                print(f"[Bank] Loaded '{args.bank_id}' ({len(subjects)} curated items): {bank_entry['title']}", flush=True)

        if not topic and not subjects:
            raise ValueError("Provide --topic, --story-preset, --bank-id, --subjects, or --plan-file.")
        if not topic:
            topic = ", ".join(subjects[:3])

        total_items = len(subjects) if subjects else default_total
        print(f"[Stage 0] Planning {mode} ({total_items} items, {trim_size}): '{topic[:100]}...'", flush=True)
        plan = call_llm_plan(
            mode,
            topic,
            age_group,
            total_items,
            subjects=subjects or None,
            character_hint=character_hint,
        )
        plan["_meta"] = {
            "mode": mode,
            "topic": topic,
            "story_preset": args.story_preset,
            "author": args.author,
            "age_group": age_group,
            "trim_size": trim_size,
            "bank_id": args.bank_id,
            "seed": deterministic_seed(f"{mode}:{plan.get('title', topic)}"),
        }

    meta = plan.get("_meta", {})
    base_seed = int(meta.get("seed", deterministic_seed(plan.get("title", "default"))))
    pages: list[dict[str, Any]] = plan.get("pages", [])
    total = len(pages)

    out_dir = args.out_dir
    art_dir = out_dir / ("backgrounds" if is_lofi else "artwork")
    art_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    style_suffix = STYLE_PRESETS[mode]
    neg_prompt = NEGATIVE_PRESETS[mode]
    image_prompts: dict[str, str] = {}
    story_blocks: list[str] = []

    for idx, p in enumerate(pages, 1):
        desc = str(p.get("visual_prompt", "")).strip()
        image_prompts[str(idx)] = f"{desc}. {style_suffix}"
        story_blocks.append(f"[Page {idx}]\n{str(p.get('text', '')).strip()}")

    (out_dir / "image_prompts.json").write_text(json.dumps(image_prompts, ensure_ascii=False, indent=2), encoding="utf-8")

    if not is_lofi:
        (out_dir / "story.txt").write_text("\n\n".join(story_blocks) + "\n", encoding="utf-8")
        book_cfg = {
            "title": plan.get("title", args.topic),
            "subtitle": plan.get("subtitle", ""),
            "author": meta.get("author", args.author),
            "book_type": mode,
            "trim_size": trim_size,
            "age_group": meta.get("age_group", args.age_group),
            "pages": total,
        }
        (out_dir / "book_config.yaml").write_text(yaml.safe_dump(book_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 2. Optional Covers (Book modes only)
    if generate_covers and not is_lofi:
        front_desc = plan.get("cover_front_prompt") or f"Vibrant children's book cover for {plan.get('title', 'book')}"
        back_desc = plan.get("cover_back_prompt") or f"Calm matching back cover scenery for {plan.get('title', 'book')}"
        cover_style = STYLE_PRESETS["advanced_story"]
        print("[Cover 1/2] Generating artwork/cover_art.jpg...", flush=True)
        raw_f = generate_image(f"{front_desc}. {cover_style}", *gen_size, negative_prompt=NEGATIVE_PRESETS["advanced_story"], seed=base_seed)
        print("   OK ->", save_asset(raw_f, art_dir / "cover_art.jpg", export_size, dpi), flush=True)
        time.sleep(1.5)

        print("[Cover 2/2] Generating artwork/cover_back.jpg...", flush=True)
        raw_b = generate_image(f"{back_desc}. {cover_style}", *gen_size, negative_prompt=NEGATIVE_PRESETS["advanced_story"], seed=base_seed + 999)
        print("   OK ->", save_asset(raw_b, art_dir / "cover_back.jpg", export_size, dpi), flush=True)
        time.sleep(1.5)

    if args.run_options == "covers_only":
        print("[Done] covers_only selected -> skipping interior pages.", flush=True)
        return

    # 3. Render requested daily batch slice
    start_i, end_i = parse_batch_range(args.batch_range, total)
    if end_i < start_i:
        print("[Done] batch_range=0 -> plan-only run complete (0 image Neurons used).", flush=True)
        return

    print(f"[Batch] Rendering items {start_i}..{end_i} of {total} ({trim_size}) using {os.getenv('CLOUDFLARE_IMAGE_MODEL', '@cf/leonardo/phoenix-1.0')}...", flush=True)
    ref_dir = art_dir / "color_ref"

    for idx in range(start_i, end_i + 1):
        p = pages[idx - 1]
        desc = str(p.get("visual_prompt", "")).strip()
        full_prompt = f"{desc}. {style_suffix}"

        if is_lofi:
            label_slug = slugify(str(p.get("text", f"scene_{idx}")))
            fname = f"bg_{idx:02d}_{label_slug}.png"
        else:
            fname = f"page{idx}.png" if is_coloring else f"page{idx}.jpg"

        max_tries = 2 if vision_audit else 1
        raw = b""
        for attempt in range(1, max_tries + 1):
            print(f"[{idx}/{total}] Generating {fname} (try {attempt}/{max_tries})...", flush=True)
            raw = generate_image(
                full_prompt,
                *gen_size,
                negative_prompt=neg_prompt,
                seed=base_seed + idx + (attempt - 1) * 1000,
            )
            if not vision_audit or attempt == max_tries:
                break
            passed, reason = audit_image(raw, mode, desc)
            if passed:
                print(f"   Vision Audit PASS ({reason})", flush=True)
                break
            print(f"   Vision Audit REJECTED ({reason}) -> regenerating...", flush=True)
            time.sleep(1.5)

        ref_dest = (ref_dir / f"page{idx}.jpg") if is_coloring else None
        info = save_asset(
            raw,
            art_dir / fname,
            export_size,
            dpi,
            clean_line_art=is_coloring,
            color_ref_dest=ref_dest,
            as_png=is_lofi,
        )
        print(f"   OK -> {fname} ({info})", flush=True)
        if idx < end_i:
            time.sleep(1.5)

    next_start = end_i + 1
    if next_start <= total:
        span = max(1, end_i - start_i + 1)
        next_end = min(total, next_start + span - 1)
        print(f"\n[NEXT DAY] Re-run with plan_run_id=<THIS_RUN_ID> and batch_range='{next_start}-{next_end}'", flush=True)
    else:
        print(f"\n[COMPLETE] All {total} items finished!", flush=True)


if __name__ == "__main__":
    main()
