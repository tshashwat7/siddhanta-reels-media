#!/usr/bin/env python3
"""KDP Kids Story & Coloring Book Asset Generator — 1:1 match for local book-builder app ($0)."""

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
import yaml
from PIL import Image, ImageFilter, ImageOps

# (Cloudflare native gen WxH <= 1MP for ~104 Neurons, 300 DPI full-bleed export WxH)
TRIM_SPECS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "8.5x8.5":   ((1024, 1024), (2625, 2625)),
    "8.25x8.25": ((1024, 1024), (2550, 2550)),
    "8x10":      ((768, 960),   (2475, 3075)),
    "7x9":       ((768, 992),   (2175, 2775)),
    "7x10":      ((768, 1024),  (2175, 3075)),
    "6x9":       ((672, 1024),  (1875, 2775)),
    "5x8":       ((640, 1024),  (1575, 2475)),
    "8.5x11":    ((768, 1024),  (2625, 3375)),
}

STORY_STYLE = (
    "Whimsical children's picture book illustration, soft watercolor and gouache, "
    "rich warm lighting, full detailed environmental background, clean expressive characters, "
    "leave gentle breathing room at top or bottom for book text, no text, no letters, no watermark"
)
COLORING_STYLE = (
    "Simple kids cartoon illustration with very thick solid black ink outlines and bright flat pastel fill colors, "
    "pure solid white background, zero shading, no gradients, no dark shadows, no black fills, "
    "full body clearly visible, simple large shapes, centered with clean white margin, no text, no watermark"
)
FRONT_COVER_STYLE = (
    "Vibrant children's picture book front cover illustration, eye-catching cheerful storybook art, "
    "rich colors, open sky or clean soft space in the upper third for title typography, no text, no letters"
)
BACK_COVER_STYLE = (
    "Soft scenic children's picture book back cover background matching the story world, "
    "calm atmospheric landscape with open uncluttered center area for blurb and barcode, no text, no letters"
)


def _cf_creds() -> tuple[str, str]:
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    tok = os.getenv("CLOUDFLARE_API_TOKEN")
    if not acc or not tok:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")
    return acc, tok


def call_llm_plan(
    book_type: str,
    topic: str,
    age_group: str,
    num_pages: int,
    subjects: list[str] | None = None,
) -> dict[str, Any]:
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    is_coloring = book_type == "coloring_book"
    if not is_coloring:
        sys_prompt = (
            "You are a bestselling children's picture book author and art director. "
            "Return ONLY valid JSON with keys: 'title', 'subtitle', 'kdp_description', 'keywords' (list of 7), "
            "'character_sheet' (dict mapping each recurring character to exact visual traits: species/age, hair/fur, outfit, colors), "
            "'front_cover', 'back_cover', 'wrap_around_cover', and "
            "'pages' (list of objects: {'page': 1, 'text': '...', 'visual_prompt': '...'}).\n"
            "STRICT RULES:\n"
            "1. Write warm, rhythmic, read-aloud story text (2-3 short sentences per page, age-appropriate).\n"
            "2. Every page MUST advance the story with new events—never repeat earlier pages.\n"
            "3. NEVER use character names in 'visual_prompt'—always paste their exact visual description from 'character_sheet'.\n"
            "4. Put the primary subject, action, and full environment in the first 14 words of every 'visual_prompt'.\n"
            "5. Max 2 characters per page. Avoid close-ups of hands holding tiny objects or any text inside scenes."
        )
    else:
        sys_prompt = (
            "You are a children's coloring & painting book designer. "
            "Return ONLY valid JSON with keys: 'title', 'subtitle', 'kdp_description', 'keywords' (list of 7), "
            "'front_cover', 'back_cover', 'wrap_around_cover', and "
            "'pages' (list of objects: {'page': 1, 'text': '...', 'visual_prompt': '...'}).\n"
            "STRICT RULES:\n"
            "1. Each page 'text' is a short joyful 1-line title/caption for kids (e.g., 'A Friendly Baby Triceratops').\n"
            "2. Every page must feature ONE distinct, joyful animal in a simple FULL-BODY standing or sitting pose on flat ground "
            "(strictly AVOID climbing hills, peeking out of burrows/holes, curled into a ball, or jumping over fences). "
            "For birds (chick, duckling, turkey, owl, rooster), ALWAYS specify 'two wings neatly folded at its sides'—NEVER raised, spread, or flapping wings. "
            "Explicitly state correct anatomy (e.g., 'four legs, one tail' or 'two folded wings, two feet').\n"
            "3. Never repeat the same subject across pages. Put the subject in the first 10 words of 'visual_prompt'."
        )

    if subjects:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(subjects, 1))
        user_prompt = (
            f"Book Type: {book_type}\n"
            f"Theme / Title Hint: {topic}\n"
            f"Target Age Group: {age_group}\n"
            f"Generate cover prompts and EXACTLY {len(subjects)} interior pages matching this exact ordered list 1-to-1.\n"
            f"Do NOT skip, merge, reorder, or substitute any item:\n{numbered}"
        )
    else:
        user_prompt = (
            f"Book Type: {book_type}\n"
            f"Topic / Theme: {topic}\n"
            f"Target Age Group: {age_group}\n"
            f"Generate exactly {num_pages} interior pages (numbered 1 to {num_pages}) plus cover prompts."
        )
    payload = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": min(8192, max(2800, num_pages * 165)),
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
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
    model_low = model.lower()
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}"}

    is_klein = "klein" in model_low
    is_schnell = "schnell" in model_low

    for attempt, backoff in enumerate((2, 4, 8), start=1):
        if is_klein:
            # FLUX.2 Klein 4B: multipart form-data (~104 Neurons/img)
            files = {
                "prompt": (None, prompt),
                "width": (None, str(width)),
                "height": (None, str(height)),
                "steps": (None, "4"),
            }
            r = requests.post(url, headers=headers, files=files, timeout=timeout)
        elif is_schnell:
            # FLUX.1 Schnell (12B): JSON payload, no negative_prompt/seed (~173-250 Neurons/img)
            payload = {
                "prompt": prompt,
                "steps": 6,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        else:
            # Phoenix 1.0 / SDXL: JSON payload with width/height
            payload = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": 25,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)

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


def audit_coloring_page(raw_bytes: bytes, subject_desc: str, timeout: int = 60) -> tuple[bool, str]:
    """Stage 1B: Catch extra limbs/tails, missing faces, or fused bodies before saving."""
    acc, tok = _cf_creds()
    model = os.getenv("CLOUDFLARE_VISION_MODEL", "@cf/meta/llama-3.2-11b-vision-instruct")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    prompt = (
        f"Expected kids coloring book subject: {subject_desc}\n"
        "Inspect this cartoon animal strictly for defects:\n"
        "Set pass=false if:\n"
        "- The drawing shows a human baby/person instead of an animal.\n"
        "- The animal has 2 tails, extra legs/arms, extra wings (e.g., a bird with 4 wings or wings sticking out behind its head), or a tail growing from its chest/front.\n"
        "- The face is missing or body parts are detached.\n"
        'Reply ONLY with valid JSON: {"pass": true/false, "reason": "short reason"}'
    )
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 100,
        "temperature": 0.0,
    }
    try:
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


def save_print_ready(
    raw_bytes: bytes,
    dest: Path,
    target_size: tuple[int, int],
    clean_line_art: bool = False,
    color_ref_dest: Path | None = None,
) -> str:
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = im.resize(target_size, Image.Resampling.LANCZOS)

        if clean_line_art:
            # 1. Save exact matching full-color reference image
            if color_ref_dest:
                color_ref_dest.parent.mkdir(parents=True, exist_ok=True)
                im.save(color_ref_dest, format="JPEG", quality=92, dpi=(300, 300), optimize=True)

            # 2. Extract dark ink outlines (preserves dark-brown/orange outlines while stripping pastel fills)
            gray = im.convert("L")
            bw = gray.point(lambda p: 0 if p < 115 else 255, mode="L")
            bw = (
                bw.filter(ImageFilter.MedianFilter(size=3))
                .point(lambda p: 255 if p > 128 else 0, mode="1")
                .convert("RGB")
            )
            bw.save(dest, format="PNG", dpi=(300, 300), optimize=True)
            return f"{bw.width}x{bw.height} PNG (B&W + Color Ref)"

        im.save(dest, format="JPEG", quality=95, subsampling=0, dpi=(300, 300), optimize=True)
        return f"{im.width}x{im.height} JPG (RGB 300 DPI)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate KDP book assets matching local book-builder spec.")
    parser.add_argument("--book-type", choices=("advanced_story", "standard_story", "coloring_book"), default="advanced_story")
    parser.add_argument("--topic", type=str, required=False, default="")
    parser.add_argument("--author", type=str, default="Shaanvi")
    parser.add_argument("--age-group", type=str, default="4-8 years")
    parser.add_argument("--pages", type=int, default=24)
    parser.add_argument("--trim-size", choices=tuple(TRIM_SPECS.keys()), default="8.5x8.5")
    parser.add_argument("--binding", choices=("paperback", "hardcover"), default="paperback")
    parser.add_argument("--paper-type", choices=("white", "cream", "premium_color", "standard_color", "standard_bw"), default="")
    parser.add_argument(
        "--subjects",
        type=str,
        default="",
        help="Optional comma-separated exact list of subjects/pages (overrides --pages count)",
    )
    parser.add_argument(
        "--skip-covers",
        action="store_true",
        help="Skip generating cover_art.jpg and cover_back.jpg (useful for 1-3 page re-rolls)",
    )
    parser.add_argument(
        "--bank-id",
        type=str,
        default="",
        help="Optional book ID from animal_books_20.json (e.g., 01_baby_farm)",
    )
    parser.add_argument(
        "--bank-file",
        type=Path,
        default=Path(__file__).resolve().parent / "banks" / "animal_books_20.json",
        help="Path to the master subject bank JSON",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out_book"))
    args = parser.parse_args()

    topic = args.topic.strip()
    age_group = args.age_group
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else []

    if args.bank_id and args.bank_id != "none":
        if not args.bank_file.is_file():
            raise FileNotFoundError(f"Subject bank not found: {args.bank_file}")
        bank = json.loads(args.bank_file.read_text(encoding="utf-8"))
        if args.bank_id not in bank:
            raise ValueError(f"Unknown --bank-id '{args.bank_id}'. Available: {list(bank.keys())}")
        entry = bank[args.bank_id]
        if not topic:
            topic = entry["topic"]
        if not age_group:
            age_group = entry.get("age_group", "4-8 years")
        # Manual --subjects still wins if you are doing a 1-3 page re-roll
        if not subjects:
            subjects = list(entry["subjects"])
        print(f"[Bank] Loaded '{args.bank_id}' ({len(subjects)} curated subjects): {entry['title']}", flush=True)

    if not topic:
        raise ValueError("Provide either --topic or --bank-id.")

    num_pages = len(subjects) if subjects else max(4, min(40, args.pages))
    is_coloring = args.book_type == "coloring_book"
    paper_type = args.paper_type or ("standard_bw" if is_coloring else "premium_color")
    gen_size, export_size = TRIM_SPECS[args.trim_size]

    print(f"[Stage 0] Planning {args.book_type} ({args.trim_size}, {num_pages} pages): '{topic}'...", flush=True)
    plan = call_llm_plan(args.book_type, topic, age_group, num_pages, subjects=subjects)

    out_dir = args.out_dir.resolve()
    art_dir = out_dir / "artwork"
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build flat image_prompts.json ("1".."N", "front_cover", "back_cover", "wrap_around_cover")
    front_prompt = f"{plan.get('front_cover', topic)}. {FRONT_COVER_STYLE}"
    back_prompt = f"{plan.get('back_cover', f'Peaceful scenic background from {topic}')}. {BACK_COVER_STYLE}"
    wrap_prompt = f"{plan.get('wrap_around_cover', front_prompt)}. {FRONT_COVER_STYLE}"

    image_prompts: dict[str, str] = {}
    story_blocks: list[str] = []

    pages = plan.get("pages", [])[:num_pages]
    page_style = COLORING_STYLE if is_coloring else STORY_STYLE

    # 2. Generate Front & Back Covers (always full-color 300 DPI JPG)
    if not args.skip_covers:
        print("[Cover 1/2] Generating artwork/cover_art.jpg...", flush=True)
        raw_front = generate_image(front_prompt, *gen_size)
        print("   OK ->", save_print_ready(raw_front, art_dir / "cover_art.jpg", export_size, clean_line_art=False), flush=True)
        time.sleep(1.5)

        print("[Cover 2/2] Generating artwork/cover_back.jpg...", flush=True)
        raw_back = generate_image(back_prompt, *gen_size)
        print("   OK ->", save_print_ready(raw_back, art_dir / "cover_back.jpg", export_size, clean_line_art=False), flush=True)
        time.sleep(1.5)

    # 3. Generate Interior Pages (page1.jpg..pageN.jpg, or lossless page1.png for coloring_book)
    ext = "png" if is_coloring else "jpg"
    ref_dir = art_dir / "color_ref"
    for idx, p in enumerate(pages, 1):
        desc = str(p.get("visual_prompt", "")).strip()
        full_prompt = f"{desc}. {page_style}"
        image_prompts[str(idx)] = full_prompt

        page_text = str(p.get("text", "")).strip()
        story_blocks.append(f"[Page {idx}]\n{page_text}")

        fname = f"page{idx}.{ext}"
        max_tries = 3 if is_coloring else 1
        raw = b""
        for attempt in range(1, max_tries + 1):
            print(f"[{idx}/{len(pages)}] Generating artwork/{fname} (try {attempt}/{max_tries})...", flush=True)
            raw = generate_image(full_prompt, *gen_size)
            if not is_coloring or attempt == max_tries:
                break
            passed, reason = audit_coloring_page(raw, desc)
            if passed:
                print(f"   Vision Audit PASS ({reason})", flush=True)
                break
            print(f"   Vision Audit REJECTED ({reason}) -> regenerating...", flush=True)
            full_prompt = f"{desc}, strictly accurate animal anatomy, simple full body pose. {page_style}"
            time.sleep(1.5)

        ref_dest = (ref_dir / f"page{idx}.jpg") if is_coloring else None
        info = save_print_ready(raw, art_dir / fname, export_size, clean_line_art=is_coloring, color_ref_dest=ref_dest)
        print(f"   OK -> {fname} ({info})", flush=True)
        if idx < len(pages):
            time.sleep(1.5)

    image_prompts["front_cover"] = front_prompt
    image_prompts["back_cover"] = back_prompt
    image_prompts["wrap_around_cover"] = wrap_prompt

    # 4. Write story.txt, image_prompts.json, book_config.yaml, and kdp_metadata.txt
    (out_dir / "story.txt").write_text("\n\n".join(story_blocks) + "\n", encoding="utf-8")
    (out_dir / "image_prompts.json").write_text(
        json.dumps(image_prompts, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    book_cfg = {
        "title": str(plan.get("title", topic)).strip(),
        "author": args.author,
        "story": "story.txt",
        "artwork": "artwork/",
        "outdir": "outputs/",
        "trim_size": args.trim_size,
        "min_pages": max(24, len(pages)),
        "binding": args.binding,
        "paper_type": paper_type,
        "book_type": args.book_type,
        "back_cover_image": "artwork/cover_back.jpg",
    }
    (out_dir / "book_config.yaml").write_text(
        yaml.safe_dump(book_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    meta_txt = (
        f"TITLE: {plan.get('title', '')}\n"
        f"SUBTITLE: {plan.get('subtitle', '')}\n"
        f"AUTHOR: {args.author}\n"
        f"TRIM_SIZE: {args.trim_size}\n\n"
        f"DESCRIPTION:\n{plan.get('kdp_description', '')}\n\n"
        f"KEYWORDS:\n" + ", ".join(plan.get("keywords", [])) + "\n"
    )
    (out_dir / "kdp_metadata.txt").write_text(meta_txt, encoding="utf-8")
    print(f"DONE -> Ready to drop into local book-builder: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
