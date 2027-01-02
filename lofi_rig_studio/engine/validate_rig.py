#!/usr/bin/env python3
"""Lofi Rig Studio — Rig Validator & Synthetic Test-Rig Generator.

Validates a Master Rig directory against the Lofi Rig Studio contract:
  - rig.json schema & bounds
  - room_fg.png (RGBA, exact resolution, 5%–65% transparent window alpha)
  - blink_patch.png (RGBA, exact resolution, non-empty eyelid patch)
  - glow_mask.png (Grayscale L, exact resolution, non-empty light mask)
  - Optional foliage_mask.png (Grayscale L, exact resolution)
  - Emits qa_debug_overlay.png (cyan window cutout, amber glow, green steam boxes)

Also supports --generate-test-rig to synthesize a complete 1920x1080 test rig
and exterior vista for end-to-end compositor verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_synthetic_test_rig(rig_dir: Path, width: int = 1920, height: int = 1080) -> Path:
    """Create a synthetic 1920x1080 Master Rig + test_backdrop.png for end-to-end QA."""
    rig_dir.mkdir(parents=True, exist_ok=True)
    win_bbox = [180, 40, 1340, 680]
    x1, y1, x2, y2 = win_bbox

    # 1. room_fg.png (RGBA) — cozy dark room, desk, mug, lamp, character, transparent window panes
    room = Image.new("RGBA", (width, height), (36, 28, 34, 255))
    draw = ImageDraw.Draw(room)

    # Back wall subtle wainscot & bookshelf silhouette
    draw.rectangle([0, 720, width, height], fill=(54, 38, 30, 255))          # wooden desk surface
    draw.rectangle([1400, 120, 1860, 720], fill=(46, 33, 28, 255))          # bookshelf
    for sy in range(180, 700, 110):
        draw.rectangle([1415, sy, 1845, sy + 12], fill=(68, 48, 38, 255))

    # Window frame & mullions (solid wood)
    draw.rectangle([x1 - 24, y1 - 24, x2 + 24, y2 + 24], fill=(62, 42, 32, 255))
    # Cut out 4 glass panes to alpha = 0
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2
    mullion = 14
    panes = [
        (x1, y1, mid_x - mullion, mid_y - mullion),
        (mid_x + mullion, y1, x2, mid_y - mullion),
        (x1, mid_y + mullion, mid_x - mullion, y2),
        (mid_x + mullion, mid_y + mullion, x2, y2),
    ]
    alpha_mask = Image.new("L", (width, height), 255)
    adraw = ImageDraw.Draw(alpha_mask)
    for px1, py1, px2, py2 in panes:
        adraw.rectangle([px1, py1, px2, py2], fill=0)
    # 1.5px edge feathering on cutout per spec
    alpha_mask = alpha_mask.filter(ImageFilter.GaussianBlur(radius=1.2))
    room.putalpha(alpha_mask)

    # Desk lamp (right side)
    draw = ImageDraw.Draw(room)
    draw.rectangle([1510, 560, 1532, 735], fill=(80, 68, 58, 255))          # stem
    draw.ellipse([1465, 720, 1575, 750], fill=(70, 58, 50, 255))            # base
    draw.polygon([(1435, 570), (1610, 570), (1570, 470), (1475, 470)], fill=(235, 178, 92, 255))

    # Coffee mug at (1140, 725) top-center
    draw.rectangle([1110, 725, 1170, 790], fill=(225, 215, 200, 255))
    draw.arc([1158, 738, 1185, 775], start=270, end=90, fill=(225, 215, 200, 255), width=6)

    # Stylized character silhouette + face (side-profile studying at desk)
    draw.ellipse([800, 500, 940, 645], fill=(238, 202, 176, 255))           # head
    draw.chord([790, 485, 945, 610], start=170, end=360, fill=(44, 34, 42, 255))  # hair
    draw.rounded_rectangle([760, 640, 985, 860], radius=36, fill=(76, 108, 92, 255))  # sage hoodie
    # Open eyes (two dark ovals)
    draw.ellipse([885, 558, 902, 574], fill=(28, 22, 24, 255))
    draw.ellipse([916, 558, 931, 574], fill=(28, 22, 24, 255))

    room_path = rig_dir / "room_fg.png"
    room.save(room_path, format="PNG")

    # 2. blink_patch.png (RGBA) — transparent everywhere except closed eyelids over open eyes
    blink = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(blink)
    bdraw.rectangle([880, 552, 936, 578], fill=(238, 202, 176, 255))        # skin-matched lid cover
    bdraw.arc([884, 560, 904, 572], start=0, end=180, fill=(38, 28, 30, 255), width=3)
    bdraw.arc([914, 560, 933, 572], start=0, end=180, fill=(38, 28, 30, 255), width=3)
    blink.save(rig_dir / "blink_patch.png", format="PNG")

    # 3. glow_mask.png (Grayscale L) — soft feathered white over desk lamp only
    glow = Image.new("L", (width, height), 0)
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([1370, 410, 1675, 680], fill=235)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=32))
    glow.save(rig_dir / "glow_mask.png", format="PNG")

    # 4. rig.json matching Master Specification Section 4
    rig_cfg: dict[str, Any] = {
        "rig_id": rig_dir.name,
        "display_name": f"Synthetic Test Rig ({rig_dir.name})",
        "resolution": [width, height],
        "window_bbox": win_bbox,
        "blink": {
            "enabled": True,
            "patch_file": "blink_patch.png",
            "duration_ms": 150,
            "timestamps_sec": [3.2, 7.8, 12.1, 12.6],
        },
        "steam_emitters": [
            {
                "name": "coffee_mug",
                "x": 1140,
                "y": 725,
                "width": 90,
                "height": 180,
                "opacity": 0.42,
            }
        ],
        "glow": {
            "mask_file": "glow_mask.png",
            "tint_rgb": [255, 196, 118],
            "strength": 0.34,
            "primary_cycles": 2,
            "secondary_cycles": 5,
        },
        "ambient_color_match": {
            "enabled": True,
            "strength": 0.14,
        },
        "foliage_sway": {
            "enabled": False,
            "mask_file": "foliage_mask.png",
            "amplitude_px": 4.0,
        },
        "recommended_recipes": [
            "lofi_01_chillhop",
            "lofi_02_dusty_boombap",
            "lofi_03_rainy_guitar",
            "lofi_04_jazz_hop",
            "lofi_08_monsoon_piano",
        ],
    }
    (rig_dir / "rig.json").write_text(json.dumps(rig_cfg, indent=2), encoding="utf-8")

    # 5. Synthetic exterior night-city vista for immediate compositor testing
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    sky = np.zeros((height, width, 3), dtype=np.float32)
    sky[:, :, 0] = 14.0 + 38.0 * (yy ** 1.4)
    sky[:, :, 1] = 22.0 + 46.0 * (yy ** 1.3)
    sky[:, :, 2] = 56.0 + 68.0 * (yy ** 1.1)
    bg = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB")
    bg_draw = ImageDraw.Draw(bg)
    # Distant moon
    bg_draw.ellipse([1040, 120, 1120, 200], fill=(242, 238, 215))
    # Distant city skyline silhouettes + lit windows
    rng = np.random.default_rng(7)
    bx = 0
    while bx < width:
        bw = int(rng.integers(60, 140))
        bh = int(rng.integers(240, 520))
        top = height - bh
        bg_draw.rectangle([bx, top, bx + bw, height], fill=(16, 20, 34))
        for wy in range(top + 18, height - 20, 26):
            for wx in range(bx + 12, min(width - 10, bx + bw - 12), 20):
                if rng.random() < 0.28:
                    bg_draw.rectangle([wx, wy, wx + 8, wy + 12], fill=(245, 206, 120))
        bx += bw + int(rng.integers(4, 18))

    backdrop_path = rig_dir / "test_backdrop.png"
    bg.save(backdrop_path, format="PNG")
    print(f"[Synthetic Rig] Created test rig + backdrop at: {rig_dir}", flush=True)
    return backdrop_path


def validate_rig(rig_dir: Path, qa_out: Path | None = None) -> tuple[bool, list[str], list[str]]:
    """Validate rig files and schema. Returns (ok, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    cfg_path = rig_dir / "rig.json"
    if not cfg_path.is_file():
        return False, [f"Missing required file: {cfg_path}"], warnings

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"Invalid JSON in {cfg_path}: {exc}"], warnings

    # Schema checks
    for key in ("rig_id", "resolution", "window_bbox", "blink", "steam_emitters", "glow", "ambient_color_match"):
        if key not in cfg:
            errors.append(f"rig.json missing required key: '{key}'")

    if errors:
        return False, errors, warnings

    res = cfg["resolution"]
    if not (isinstance(res, list) and len(res) == 2 and all(isinstance(v, int) and v > 0 for v in res)):
        errors.append(f"Invalid resolution: {res} (expected [width, height] positive ints)")
        return False, errors, warnings
    w, h = res[0], res[1]

    bbox = cfg["window_bbox"]
    if not (isinstance(bbox, list) and len(bbox) == 4 and 0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h):
        errors.append(f"Invalid window_bbox: {bbox} for resolution {w}x{h}")

    # 1. room_fg.png
    room_path = rig_dir / "room_fg.png"
    room_rgba: Image.Image | None = None
    if not room_path.is_file():
        errors.append(f"Missing required file: {room_path}")
    else:
        with Image.open(room_path) as im:
            if im.size != (w, h):
                errors.append(f"room_fg.png size {im.size} != rig.json resolution {(w, h)}")
            if im.mode != "RGBA":
                errors.append(f"room_fg.png mode is '{im.mode}' (must be 'RGBA' with alpha channel)")
            else:
                room_rgba = im.copy()
                alpha = np.asarray(room_rgba.getchannel("A"), dtype=np.uint8)
                zero_ratio = float((alpha == 0).mean())
                if not (0.05 <= zero_ratio <= 0.65):
                    errors.append(
                        f"room_fg.png transparent cutout ratio is {zero_ratio * 100:.2f}% "
                        "(expected between 5.0% and 65.0%)"
                    )
                else:
                    print(f"[OK] room_fg.png: {w}x{h} RGBA, window alpha==0 ratio = {zero_ratio * 100:.2f}%", flush=True)

    # 2. blink_patch.png
    blink_cfg = cfg.get("blink", {})
    blink_rgba: Image.Image | None = None
    if blink_cfg.get("enabled", False):
        blink_file = rig_dir / str(blink_cfg.get("patch_file", "blink_patch.png"))
        if not blink_file.is_file():
            errors.append(f"blink.enabled=true but missing file: {blink_file}")
        else:
            with Image.open(blink_file) as im:
                if im.size != (w, h):
                    errors.append(f"{blink_file.name} size {im.size} != {(w, h)}")
                if im.mode != "RGBA":
                    errors.append(f"{blink_file.name} mode is '{im.mode}' (must be 'RGBA')")
                else:
                    blink_rgba = im.copy()
                    b_alpha = np.asarray(blink_rgba.getchannel("A"), dtype=np.uint8)
                    opaque_ratio = float((b_alpha > 10).mean())
                    if opaque_ratio == 0.0:
                        errors.append(f"{blink_file.name} is completely transparent (no eyelid pixels found)")
                    elif opaque_ratio > 0.15:
                        warnings.append(
                            f"{blink_file.name} covers {opaque_ratio * 100:.1f}% of frame "
                            "(expected a small localized eyelid patch)"
                        )
                    else:
                        print(f"[OK] {blink_file.name}: {w}x{h} RGBA, patch coverage = {opaque_ratio * 100:.3f}%", flush=True)

    # 3. glow_mask.png
    glow_cfg = cfg.get("glow", {})
    glow_l: Image.Image | None = None
    glow_file = rig_dir / str(glow_cfg.get("mask_file", "glow_mask.png"))
    if not glow_file.is_file():
        errors.append(f"Missing required glow mask: {glow_file}")
    else:
        with Image.open(glow_file) as im:
            if im.size != (w, h):
                errors.append(f"{glow_file.name} size {im.size} != {(w, h)}")
            glow_l = im.convert("L")
            g_arr = np.asarray(glow_l, dtype=np.uint8)
            if int(g_arr.max()) < 10:
                warnings.append(f"{glow_file.name} is nearly pure black (max={int(g_arr.max())})")
            else:
                print(f"[OK] {glow_file.name}: {w}x{h} L, lit coverage = {(g_arr > 20).mean() * 100:.2f}%", flush=True)

    # 4. Optional foliage_mask.png
    foliage_cfg = cfg.get("foliage_sway", {})
    if foliage_cfg.get("enabled", False):
        fol_file = rig_dir / str(foliage_cfg.get("mask_file", "foliage_mask.png"))
        if not fol_file.is_file():
            errors.append(f"foliage_sway.enabled=true but missing file: {fol_file}")
        else:
            with Image.open(fol_file) as im:
                if im.size != (w, h):
                    errors.append(f"{fol_file.name} size {im.size} != {(w, h)}")

    # 5. Steam emitters bounds
    emitters = cfg.get("steam_emitters", [])
    for em in emitters:
        ex, ey = em.get("x", -1), em.get("y", -1)
        if not (0 <= ex < w and 0 <= ey < h):
            errors.append(f"Steam emitter '{em.get('name', '?')}' origin ({ex}, {ey}) out of bounds {w}x{h}")

    # 6. Build qa_debug_overlay.png if room_fg is valid
    if room_rgba is not None:
        out_path = qa_out or (rig_dir / "qa_debug_overlay.png")
        _write_qa_overlay(room_rgba, glow_l, blink_rgba, cfg, out_path)
        print(f"[QA] Saved visual debug overlay -> {out_path}", flush=True)

    return len(errors) == 0, errors, warnings


def _write_qa_overlay(
    room_rgba: Image.Image,
    glow_l: Image.Image | None,
    blink_rgba: Image.Image | None,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """Highlight window cutout in cyan, glow mask in amber, and steam emitter boxes in green."""
    w, h = room_rgba.size
    room_arr = np.asarray(room_rgba, dtype=np.float32)
    alpha = room_arr[:, :, 3:4] / 255.0

    # Slate background + cyan tint wherever alpha < 1.0 (window cutout)
    bg = np.full((h, w, 3), [18.0, 28.0, 38.0], dtype=np.float32)
    cyan = np.array([0.0, 225.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    cutout_strength = np.clip(1.0 - alpha, 0.0, 1.0)
    comp = room_arr[:, :, :3] * alpha + (bg * 0.45 + cyan * 0.55) * cutout_strength

    # Overlay glow_mask in amber
    if glow_l is not None:
        g = (np.asarray(glow_l, dtype=np.float32) / 255.0)[:, :, None]
        amber = np.array([255.0, 185.0, 40.0], dtype=np.float32).reshape(1, 1, 3)
        comp = comp * (1.0 - g * 0.55) + amber * (g * 0.55)

    qa_im = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(qa_im)

    # Window bbox in cyan
    x1, y1, x2, y2 = cfg["window_bbox"]
    draw.rectangle([x1, y1, x2, y2], outline=(0, 240, 255), width=3)
    draw.text((x1 + 8, y1 + 8), "window_bbox (cyan = alpha 0 cutout)", fill=(0, 240, 255))

    # Steam emitter boxes in green
    for em in cfg.get("steam_emitters", []):
        cx, cy = int(em["x"]), int(em["y"])
        ew, eh = int(em.get("width", 90)), int(em.get("height", 180))
        bx1, by1 = max(0, cx - ew // 2), max(0, cy - eh)
        bx2, by2 = min(w - 1, cx + ew // 2), min(h - 1, cy)
        draw.rectangle([bx1, by1, bx2, by2], outline=(60, 240, 110), width=3)
        draw.line([(cx - 10, cy), (cx + 10, cy)], fill=(60, 240, 110), width=2)
        draw.line([(cx, cy - 10), (cx, cy + 10)], fill=(60, 240, 110), width=2)
        draw.text((bx1 + 6, by1 + 6), f"steam:{em.get('name', 'mug')}", fill=(60, 240, 110))

    # Blink patch bbox in magenta
    if blink_rgba is not None:
        bbox = blink_rgba.getbbox()
        if bbox:
            draw.rectangle(bbox, outline=(255, 80, 220), width=2)
            draw.text((bbox[0], max(0, bbox[1] - 16)), "blink_patch", fill=(255, 80, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    qa_im.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Lofi Rig Studio Master Rig (or generate a synthetic test rig)")
    parser.add_argument("--rig-dir", type=Path, required=True, help="Path to rig folder (e.g. lofi_rig_studio/assets/rigs/solo_study_desk)")
    parser.add_argument("--qa-out", type=Path, default=None, help="Optional output path for qa_debug_overlay.png")
    parser.add_argument("--generate-test-rig", action="store_true", help="Generate a synthetic 1920x1080 test rig + test_backdrop.png before validating")
    args = parser.parse_args()

    if args.generate_test_rig:
        generate_synthetic_test_rig(args.rig_dir)

    ok, errors, warnings = validate_rig(args.rig_dir, qa_out=args.qa_out)
    for w_msg in warnings:
        print(f"[WARN] {w_msg}", flush=True)
    for e_msg in errors:
        print(f"[FAIL] {e_msg}", file=sys.stderr, flush=True)

    if not ok:
        sys.exit(1)
    print(f"[PASS] Rig '{args.rig_dir.name}' passed all checks.", flush=True)


if __name__ == "__main__":
    main()
