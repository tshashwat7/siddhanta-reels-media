#!/usr/bin/env python3
"""KDP Kids Story & Painting/Coloring Book Asset Generator (Cloudflare Workers AI, $0)."""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageFilter, ImageOps

ASPECT_SIZES = {
    "square": (1024, 1024),     # 8.5x8.5" KDP kids storybooks
    "portrait": (768, 1024),    # 8.5x11" KDP coloring/painting books
    "landscape": (1024, 768),
}

STORY_STYLE = (
    "Whimsical children's picture book illustration, soft watercolor and gouache, "
    "bright cheerful pastel colors, clean expressive character design, no text, no letters, no watermark"
)
COLORING_STYLE = (
    "Kids coloring book page, bold thick clean black ink outlines on pure solid white background, "
    "simple large shapes for young children, flat 2D line art, zero shading, no gray tones, no gradients, "
    "no color, no text, no watermark, centered with clean white margin"
)
COVER_STYLE = (
    "Vibrant children's book cover illustration, eye-catching cheerful storybook art, "
    "rich warm colors, clean focal composition with open sky space at top for title, no text, no letters"
)


def _cf_creds() -> tuple[str, str]:
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    tok = os.getenv("CLOUDFLARE_API_TOKEN")
    if not acc or not tok:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")
    return acc, tok


def call_llm_plan(book_type: str, topic: str, age_group: str, num_pages: int) -> dict[str, Any]:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    if book_type == "story":
        sys_prompt = (
            "You are a bestselling children's picture book author and art director. "
            "Return ONLY valid JSON with keys: 'title', 'subtitle', 'kdp_description', 'keywords' (list of 7), "
            "'character_sheet' (dict of main characters with exact visual traits: age, hair, outfit, colors), "
            "'cover_prompt', and 'pages' (list of objects: {'page': 1, 'text': '...', 'visual_prompt': '...'}).\n"
            "STRICT RULES:\n"
            "1. Keep each page's 'text' warm, engaging, and age-appropriate (2-3 short sentences).\n"
            "2. NEVER use character names in 'visual_prompt'—always paste their exact description from 'character_sheet'.\n"
            "3. Put the main subject, action, and setting in the first 12 words of every 'visual_prompt'.\n"
            "4. Max 2 characters per page. Avoid complex hand close-ups or tiny text inside scenes."
        )
    else:
        sys_prompt = (
            "You are a children's coloring & painting book designer. "
            "Return ONLY valid JSON with keys: 'title', 'subtitle', 'kdp_description', 'keywords' (list of 7), "
            "'cover_prompt', and 'pages' (list of objects: {'page': 1, 'label': '...', 'visual_prompt': '...'}).\n"
            "STRICT RULES:\n"
            "1. Every page must feature ONE clear, joyful, kid-friendly subject (animal, vehicle, fairy-tale object, nature scene) "
            "with simple uncluttered shapes easy to paint or color.\n"
            "2. Every page must be distinct—never repeat the same subject twice.\n"
            "3. Put the subject and simple background elements in the first 12 words of 'visual_prompt'."
        )

    user_prompt = (
        f"Book Type: {book_type}\n"
        f"Topic / Theme: {topic}\n"
        f"Target Age Group: {age_group}\n"
        f"Generate exactly {num_pages} interior pages plus 1 cover prompt."
    )
    payload = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": min(8192, max(2600, num_pages * 150)),
        "temperature": 0.5,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=180)
    if not r.ok:
        raise RuntimeError(f"Cloudflare LLM HTTP {r.status_code}: {r.text[:600]}")

    resp = r.json().get("result", {}).get("response", "")
    if isinstance(resp, dict):
        return resp
    raw = str(resp).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"LLM did not return JSON:\n{raw[:500]}")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return ast.literal_eval(m.group(0))


def generate_image(prompt: str, width: int, height: int, timeout: int = 180) -> bytes:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}"}

    for attempt, backoff in enumerate((2, 4, 8), start=1):
        files = {
            "prompt": (None, prompt),
            "width": (None, str(width)),
            "height": (None, str(height)),
            "steps": (None, "4"),
        }
        r = requests.post(url, headers=headers, files=files, timeout=timeout)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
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


def save_image(
    raw_bytes: bytes,
    dest: Path,
    clean_line_art: bool = False,
    export_size: tuple[int, int] | None = None,
) -> str:
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if export_size:
            im = im.resize(export_size, Image.Resampling.LANCZOS)

        if clean_line_art:
            # Force crisp pure black (#000000) lines on pure white (#FFFFFF) for KDP print
            gray = ImageOps.autocontrast(im.convert("L"), cutoff=2)
            gray = gray.filter(ImageFilter.SHARPEN)
            bw = gray.point(lambda p: 255 if p > 185 else 0, mode="1").convert("RGB")
            bw.save(dest, format="PNG", dpi=(300, 300), optimize=True)
            return f"{bw.width}x{bw.height} (B&W 300 DPI)"

        im.save(dest, format="PNG", dpi=(300, 300), optimize=True)
        return f"{im.width}x{im.height} (RGB 300 DPI)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate KDP Kids Story or Coloring Book assets.")
    parser.add_argument("--type", choices=("story", "coloring"), required=True)
    parser.add_argument("--topic", type=str, required=True, help="Book theme or story idea")
    parser.add_argument("--age-group", type=str, default="4-8 years")
    parser.add_argument("--pages", type=int, default=20, help="Number of interior pages (8-35)")
    parser.add_argument("--aspect", choices=("square", "portrait", "landscape"), default="square")
    parser.add_argument("--export-res", type=str, default="", help="Optional final WxH resize (e.g. 2550x2550 or 2550x3300)")
    parser.add_argument("--out-dir", type=Path, default=Path("out_book"))
    args = parser.parse_args()

    num_pages = max(4, min(35, args.pages))
    gen_w, gen_h = ASPECT_SIZES[args.aspect]
    export_size = None
    if args.export_res and "x" in args.export_res.lower():
        ew, eh = args.export_res.lower().split("x", 1)
        export_size = (int(ew), int(eh))

    print(f"[Stage 0] Planning {args.type} book: '{args.topic}' ({num_pages} pages)...", flush=True)
    plan = call_llm_plan(args.type, args.topic, args.age_group, num_pages)

    out_dir = args.out_dir.resolve()
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Cover (always full color)
    cover_prompt = f"{plan.get('cover_prompt', args.topic)}. {COVER_STYLE}"
    print("[Cover] Generating full-color cover...", flush=True)
    cover_raw = generate_image(cover_prompt, gen_w, gen_h)
    cover_dims = save_image(cover_raw, out_dir / "cover.png", clean_line_art=False, export_size=export_size)
    print(f"   OK -> cover.png ({cover_dims})", flush=True)
    time.sleep(1.5)

    # 2. Generate Interior Pages
    style_suffix = STORY_STYLE if args.type == "story" else COLORING_STYLE
    is_coloring = args.type == "coloring"
    story_lines: list[str] = [f"# {plan.get('title', args.topic)}\n"]

    pages = plan.get("pages", [])[:num_pages]
    for idx, p in enumerate(pages, 1):
        fname = f"page_{idx:02d}.png"
        p["image_file"] = f"pages/{fname}"
        desc = str(p.get("visual_prompt", "")).strip()
        full_prompt = f"{desc}. {style_suffix}"

        print(f"[{idx}/{len(pages)}] Generating {fname}...", flush=True)
        raw = generate_image(full_prompt, gen_w, gen_h)
        dims = save_image(raw, pages_dir / fname, clean_line_art=is_coloring, export_size=export_size)
        print(f"   OK -> {fname} ({dims})", flush=True)

        if args.type == "story":
            story_lines.append(f"## Page {idx:02d}\n{p.get('text', '').strip()}\n")
        else:
            story_lines.append(f"Page {idx:02d}: {p.get('label', '').strip()}")

        if idx < len(pages):
            time.sleep(1.5)

    # 3. Save clean content files for your local book app
    (out_dir / "book_content.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "story_pages.txt").write_text("\n".join(story_lines), encoding="utf-8")

    meta_txt = (
        f"TITLE: {plan.get('title', '')}\n"
        f"SUBTITLE: {plan.get('subtitle', '')}\n\n"
        f"DESCRIPTION:\n{plan.get('kdp_description', '')}\n\n"
        f"KEYWORDS:\n" + ", ".join(plan.get("keywords", [])) + "\n"
    )
    (out_dir / "kdp_metadata.txt").write_text(meta_txt, encoding="utf-8")
    print(f"DONE -> Ready for local book app in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
