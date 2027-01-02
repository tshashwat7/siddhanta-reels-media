#!/usr/bin/env python3
"""Lofi Rig Studio — Exterior Backdrop Generator (Module B).

Generates strictly exterior-only 16:9 vistas (1024x576 -> 1920x1080 Lanczos)
via Cloudflare Workers AI (@cf/leonardo/phoenix-1.0 or flux-1-schnell).

Supports:
  - single_night: 1 vista (midnight.png)
  - 3_phase_dusk_to_midnight: 3 vistas (dusk.png, twilight.png, midnight.png)
    with a locked deterministic seed so the outdoor geography stays consistent.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps


def _cf_creds() -> tuple[str, str]:
    acc = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tok = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not acc or not tok:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")
    return acc, tok


def deterministic_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 2147483647


def generate_cf_image(
    prompt: str,
    negative_prompt: str,
    model: str,
    seed: int,
    width: int = 1024,
    height: int = 576,
    timeout: int = 180,
) -> bytes:
    acc, tok = _cf_creds()
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {tok}"}
    model_low = model.lower()

    r: requests.Response | None = None
    for attempt, backoff in enumerate((2, 5, 10), start=1):
        if "schnell" in model_low:
            r = requests.post(
                url,
                headers=headers,
                json={"prompt": prompt, "steps": 6},
                timeout=timeout,
            )
        elif "phoenix" in model_low:
            payload: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": width,
                "height": height,
                "num_steps": 25,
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
                "guidance": 6.0,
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

    assert r is not None
    if "image/" in r.headers.get("content-type", ""):
        return r.content

    res = r.json().get("result", {})
    enc = res.get("image") or res.get("data")
    if isinstance(enc, list) and enc:
        enc = enc[0]
    if not enc:
        raise RuntimeError(f"Unexpected Cloudflare response keys: {list(res.keys())}")
    if isinstance(enc, str) and enc.startswith("data:"):
        enc = enc.split(",", 1)[1]
    return base64.b64decode(enc)


def save_1080p_png(raw_bytes: bytes, dest: Path, target_size: tuple[int, int] = (1920, 1080)) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, target_size, method=Image.Resampling.LANCZOS)
        im.save(dest, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lofi Rig Studio — Exterior-Only Backdrop Generator")
    parser.add_argument(
        "--bank-file",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "banks" / "vista_recipes.json",
    )
    parser.add_argument("--recipe", type=str, default="lofi_08_monsoon_piano")
    parser.add_argument("--custom-prompt", type=str, default="")
    parser.add_argument(
        "--progression",
        choices=["single_night", "3_phase_dusk_to_midnight"],
        default="single_night",
    )
    parser.add_argument("--weather", choices=["auto", "rain", "snow", "clear_stars", "clouds_only"], default="auto")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/leonardo/phoenix-1.0"),
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional explicit seed override")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    bank = json.loads(args.bank_file.read_text(encoding="utf-8"))
    style_suffix: str = bank["style_suffix"]
    negative_prompt: str = bank["negative_prompt"]
    phase_mods: dict[str, str] = bank["phase_modifiers"]
    recipes: dict[str, Any] = bank["recipes"]

    custom = args.custom_prompt.strip()
    if custom:
        base_vista = custom
        resolved_weather = "rain" if args.weather == "auto" else args.weather
        seed_key = f"custom:{custom}"
    else:
        if args.recipe not in recipes:
            raise ValueError(f"Unknown recipe '{args.recipe}'. Available: {', '.join(recipes.keys())}")
        entry = recipes[args.recipe]
        base_vista = entry["base_vista"]
        resolved_weather = entry.get("default_weather", "rain") if args.weather == "auto" else args.weather
        seed_key = f"{args.recipe}:{base_vista}"

    locked_seed = args.seed if args.seed is not None else deterministic_seed(seed_key)
    phases = ["midnight"] if args.progression == "single_night" else ["dusk", "twilight", "midnight"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []

    print(
        f"[Backdrop] recipe={args.recipe}, progression={args.progression}, "
        f"weather={resolved_weather}, model={args.model}, seed={locked_seed}",
        flush=True,
    )

    for idx, phase in enumerate(phases, start=1):
        phase_desc = phase_mods[phase]
        full_prompt = f"{base_vista}, {phase_desc}. {style_suffix}"
        dest = args.out_dir / f"{phase}.png"

        print(f"[{idx}/{len(phases)}] Generating {dest.name}...", flush=True)
        raw = generate_cf_image(
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            model=args.model,
            seed=locked_seed,
        )
        save_1080p_png(raw, dest)
        print(f"   OK -> {dest} (1920x1080 PNG)", flush=True)
        generated.append({"phase": phase, "path": str(dest), "prompt": full_prompt})
        if idx < len(phases):
            time.sleep(1.5)

    manifest = {
        "recipe": args.recipe,
        "progression": args.progression,
        "resolved_weather": resolved_weather,
        "model": args.model,
        "seed": locked_seed,
        "backdrops": generated,
    }
    manifest_path = args.out_dir / "backdrops_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
