#!/usr/bin/env python3
"""Lofi Rig Studio — Layered 2D Z-Order Compositor (Pillow + NumPy -> FFmpeg).

Composites a 16s or 20s seamless 1080p loop @ 24fps in strict Z-order:
  [Z=0] Swappable Outdoor Backdrop Vista
  [Z=1] Exterior Weather & Sky Motion (cloud drift, 4-pt twinkling stars, 2-layer rain/snow)
  [Z=2] Window Glass Layer (subtle 6% reflection + optional glass rain droplets)
  [Z=3] Foreground Room & Character (room_fg.png RGBA, auto-tinted to backdrop)
  [Z=4] Timed Eye-Blink Overlay (blink_patch.png with 1-frame 50% feathering)
  [Z=5] Localized Rising Coffee/Tea Steam (strictly inside steam_emitters boxes)
  [Z=6] Warm Lamp / Fireplace Breathing Glow (driven by glow_mask.png)
  [Z=7] Interior Floating Warm Dust Motes
  [Z=8] Subtle Film Grain + Vignette + Optional Cosine Micro-Zoom
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def load_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, size, method=Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32)


def load_rgba(path: Path, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        im = im.convert("RGBA")
        if im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)
        return arr[:, :, :3], arr[:, :, 3:4] / 255.0


def load_mask_l(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        if im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def compute_ambient_tint(
    backdrop: np.ndarray,
    window_bbox: list[int],
    strength: float,
) -> np.ndarray:
    """Compute a subtle color-temperature multiplier from the exterior backdrop inside window_bbox."""
    if strength <= 0.0:
        return np.ones((1, 1, 3), dtype=np.float32)
    x1, y1, x2, y2 = window_bbox
    crop = backdrop[y1:y2, x1:x2]
    mean_rgb = crop.mean(axis=(0, 1))
    # Normalize around luminance so we shift color temperature without darkening the room
    lum = max(1.0, float(mean_rgb.mean()))
    norm_tint = np.clip(mean_rgb / lum, 0.72, 1.32)
    mult = (1.0 - strength) + strength * norm_tint
    return mult.reshape(1, 1, 3).astype(np.float32)


def build_cloud_tile(width: int, height: int, seed: int) -> np.ndarray:
    """Create a horizontally tileable soft cloud wisp alpha layer in the upper 55% of frame."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(18):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(int(height * 0.05), int(height * 0.48)))
        rx = int(rng.integers(140, 340))
        ry = int(rng.integers(26, 68))
        val = int(rng.integers(18, 42))
        for ox in (-width, 0, width):
            draw.ellipse([cx + ox - rx, cy - ry, cx + ox + rx, cy + ry], fill=val)
    im = im.filter(ImageFilter.GaussianBlur(radius=38))
    return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def build_exterior_stars(
    backdrop: np.ndarray,
    window_bbox: list[int],
    rng: np.random.Generator,
    count: int = 44,
) -> list[tuple[int, int, float, int, float]]:
    """Sample 4-point twinkling star positions strictly in dark upper exterior sky."""
    x1, y1, x2, y2 = window_bbox
    sub = backdrop[y1:y2, x1:x2]
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    sky = lum < 95.0
    sky[int(sky.shape[0] * 0.65) :, :] = False
    ys, xs = np.where(sky)
    if len(xs) < 10:
        return []
    pick = rng.choice(len(xs), size=min(count, len(xs)), replace=False)
    stars = []
    for idx in pick:
        sx = int(x1 + xs[idx])
        sy = int(y1 + ys[idx])
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        freq = int(rng.choice([1, 2, 3]))
        amp = float(rng.uniform(0.5, 1.0))
        stars.append((sx, sy, phase, freq, amp))
    return stars


def build_rain_tile(width: int, height: int, count: int, length: int, angle_dx: int, seed: int) -> np.ndarray:
    """Create a tileable 2D rain streak sheet that wraps seamlessly."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(count):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        ln = int(rng.integers(max(8, length - 10), length + 10))
        alpha = int(rng.integers(80, 195))
        dx = int(round(angle_dx * (ln / max(1, length))))
        for ox in (-width, 0, width):
            for oy in (-height, 0, height):
                x1, y1 = x0 + ox, y0 + oy
                if -60 <= x1 <= width + 60 and -60 <= y1 <= height + 60:
                    draw.line((x1, y1, x1 + dx, y1 + ln), fill=alpha, width=1)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    return np.asarray(im, dtype=np.float32) / 255.0


def build_snow_tile(width: int, height: int, count: int, radius: int, seed: int) -> np.ndarray:
    """Create a tileable 2D soft snowflake sheet that wraps seamlessly."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(count):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        r = int(rng.integers(max(1, radius - 1), radius + 2))
        alpha = int(rng.integers(110, 220))
        for ox in (-width, 0, width):
            for oy in (-height, 0, height):
                cx, cy = x0 + ox, y0 + oy
                if -10 <= cx <= width + 10 and -10 <= cy <= height + 10:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=alpha)
    im = im.filter(ImageFilter.GaussianBlur(radius=1.0))
    return np.asarray(im, dtype=np.float32) / 255.0


def build_glass_reflection_map(width: int, height: int, strength: float) -> np.ndarray:
    """Subtle diagonal glass sheen across the window pane."""
    if strength <= 0.0:
        return np.zeros((height, width, 1), dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    diag = (xx / width) * 0.7 + (yy / height) * 0.3
    band1 = np.exp(-((diag - 0.32) / 0.06) ** 2)
    band2 = 0.55 * np.exp(-((diag - 0.44) / 0.025) ** 2)
    return (np.clip(band1 + band2, 0.0, 1.0) * strength)[:, :, None].astype(np.float32)


def build_glass_droplets(window_bbox: list[int], count: int, seed: int) -> list[dict[str, float]]:
    """Slow-sliding rain droplets on the window glass (Z=2)."""
    rng = np.random.default_rng(seed)
    x1, y1, x2, y2 = window_bbox
    drops = []
    for _ in range(count):
        drops.append({
            "x": float(rng.uniform(x1 + 8, x2 - 8)),
            "y0": float(rng.uniform(y1, y2)),
            "speed_cycles": float(rng.choice([1, 2])),
            "alpha": float(rng.uniform(0.18, 0.40)),
        })
    return drops


def compute_blink_schedule(
    total_frames: int,
    fps: int,
    blink_cfg: dict[str, Any],
) -> np.ndarray:
    """Return per-frame blink opacity [0..1] with 1-frame 50% feathering on entry/exit."""
    schedule = np.zeros(total_frames, dtype=np.float32)
    if not blink_cfg.get("enabled", False):
        return schedule
    dur_frames = max(2, int(round((float(blink_cfg.get("duration_ms", 150)) / 1000.0) * fps)))
    for ts in blink_cfg.get("timestamps_sec", []):
        start = int(round(float(ts) * fps))
        for offset in range(dur_frames):
            idx = (start + offset) % total_frames
            if offset == 0 or offset == dur_frames - 1:
                schedule[idx] = max(schedule[idx], 0.5)
            else:
                schedule[idx] = 1.0
    return schedule


def precompute_steam_grid(emitter: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Precompute coordinate grids for procedural seamless rising steam inside emitter box."""
    cx = int(emitter["x"])
    cy = int(emitter["y"])
    ew = max(24, int(emitter.get("width", 90)))
    eh = max(48, int(emitter.get("height", 180)))
    x1 = max(0, cx - ew // 2)
    x2 = min(width, cx + ew // 2)
    y1 = max(0, cy - eh)
    y2 = min(height, cy)
    bh, bw = y2 - y1, x2 - x1
    # Normalized coordinates: yn=0 at mug rim (bottom), yn=1 at top of plume
    yn = np.linspace(1.0, 0.0, bh, dtype=np.float32)[:, None]
    xn = np.linspace(-1.0, 1.0, bw, dtype=np.float32)[None, :]
    # Vertical envelope: fades in above mug rim and fades out smoothly at top
    v_env = np.maximum(0.0, np.sin(np.clip(yn, 0.0, 1.0) * math.pi)) ** 0.85
    # Horizontal taper: narrow at mug rim, slightly wider as it rises
    spread = 0.42 + 0.38 * yn
    h_env = np.exp(-((xn / spread) ** 2) * 2.2)
    return {
        "x1": x1, "x2": x2, "y1": y1, "y2": y2,
        "xn": xn, "yn": yn,
        "env": (v_env * h_env).astype(np.float32),
        "opacity": float(emitter.get("opacity", 0.42)),
    }


def render_steam_patch(grid: dict[str, Any], u: float) -> np.ndarray:
    """Render seamless curling steam wisps at periodic phase u in [0, 1)."""
    xn, yn = grid["xn"], grid["yn"]
    # Two rising, curling wisps with exact integer cycle counts (2 and 3)
    wisp1 = np.exp(-(((xn - 0.22 * np.sin(2.0 * math.pi * (yn * 1.4 - 2.0 * u))) / 0.28) ** 2))
    wisp2 = np.exp(-(((xn + 0.26 * np.sin(2.0 * math.pi * (yn * 1.8 - 3.0 * u + 0.35))) / 0.34) ** 2))
    density = (0.58 * wisp1 + 0.42 * wisp2) * grid["env"] * grid["opacity"]
    return np.clip(density, 0.0, 0.75)[:, :, None].astype(np.float32)


def build_dust_motes(width: int, height: int, count: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    return [
        {
            "x0": float(rng.uniform(0, width)),
            "y0": float(rng.uniform(0, height)),
            "sway_amp": float(rng.uniform(8.0, 24.0)),
            "sway_freq": float(rng.choice([1, 2])),
            "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "alpha": float(rng.uniform(0.14, 0.36)),
        }
        for _ in range(count)
    ]


def build_vignette(width: int, height: int, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return np.ones((height, width, 1), dtype=np.float32)
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = xx * xx + yy * yy
    vig = 1.0 - strength * np.clip((r2 - 0.45) / 1.55, 0.0, 1.0)
    return vig[:, :, None].astype(np.float32)


def apply_cosine_zoom(rgb_u8: np.ndarray, zoom: float) -> np.ndarray:
    if zoom <= 1.00001:
        return rgb_u8
    h, w, _ = rgb_u8.shape
    inv = 1.0 / zoom
    tx = (w - w * inv) * 0.5
    ty = (h - h * inv) * 0.5
    im = Image.fromarray(rgb_u8, mode="RGB")
    zoomed = im.transform((w, h), Image.Transform.AFFINE, (inv, 0.0, tx, 0.0, inv, ty), resample=Image.Resampling.BILINEAR)
    return np.asarray(zoomed, dtype=np.uint8)


def composite_loop(
    rig_dir: Path,
    backdrop_path: Path,
    out_mp4: Path,
    weather_fx: str = "rain",
    loop_sec: int = 16,
    fps: int = 24,
    zoom_strength: float = 0.005,
    grain_strength: float = 2.2,
    vignette_strength: float = 0.18,
    glass_reflection: float = 0.06,
    seed: int = 42,
) -> None:
    cfg = json.loads((rig_dir / "rig.json").read_text(encoding="utf-8"))
    w, h = int(cfg["resolution"][0]), int(cfg["resolution"][1])
    window_bbox = [int(v) for v in cfg["window_bbox"]]
    total_frames = fps * loop_sec
    rng = np.random.default_rng(seed)

    # [Z=0] Outdoor Backdrop
    backdrop = load_rgb(backdrop_path, (w, h))

    # [Z=3] Foreground Room & Character + Automatic Ambient Color-Temp Match
    room_rgb, room_alpha = load_rgba(rig_dir / "room_fg.png", (w, h))
    amb_cfg = cfg.get("ambient_color_match", {})
    amb_strength = float(amb_cfg.get("strength", 0.14)) if amb_cfg.get("enabled", True) else 0.0
    amb_mult = compute_ambient_tint(backdrop, window_bbox, amb_strength)
    room_rgb_tinted = np.clip(room_rgb * amb_mult, 0.0, 255.0)
    inv_room_alpha = 1.0 - room_alpha

    # [Z=4] Eye-Blink Patch (same ambient tint so eyelids match face)
    blink_cfg = cfg.get("blink", {})
    blink_schedule = compute_blink_schedule(total_frames, fps, blink_cfg)
    blink_rgb, blink_alpha = (None, None)
    if blink_cfg.get("enabled", False):
        b_path = rig_dir / str(blink_cfg.get("patch_file", "blink_patch.png"))
        b_rgb, b_alpha = load_rgba(b_path, (w, h))
        blink_rgb = np.clip(b_rgb * amb_mult, 0.0, 255.0)
        blink_alpha = b_alpha

    # [Z=5] Localized Steam Grids
    steam_grids = [precompute_steam_grid(em, w, h) for em in cfg.get("steam_emitters", [])]
    steam_color = np.array([242.0, 238.0, 232.0], dtype=np.float32).reshape(1, 1, 3)

    # [Z=6] Warm Lamp / Fireplace Glow Mask
    glow_cfg = cfg.get("glow", {})
    glow_mask = load_mask_l(rig_dir / str(glow_cfg.get("mask_file", "glow_mask.png")), (w, h))
    glow_tint = (np.array(glow_cfg.get("tint_rgb", [255, 196, 118]), dtype=np.float32) / 255.0).reshape(1, 1, 3)
    glow_strength = float(glow_cfg.get("strength", 0.34))
    glow_c1 = int(glow_cfg.get("primary_cycles", 2))
    glow_c2 = int(glow_cfg.get("secondary_cycles", 5))
    glow_layer = glow_mask * glow_tint * (255.0 * glow_strength)

    # [Z=1] Exterior Weather & Sky Layers
    use_rain = weather_fx in ("auto", "rain")
    use_snow = weather_fx == "snow"
    use_stars = weather_fx in ("auto", "clear_stars", "rain", "snow")
    clouds = build_cloud_tile(w, h, seed=seed + 10)
    cloud_color = np.array([165.0, 178.0, 208.0], dtype=np.float32).reshape(1, 1, 3)
    stars = build_exterior_stars(backdrop, window_bbox, rng, count=44) if use_stars else []

    rain_far = build_rain_tile(w, h, count=200, length=24, angle_dx=-4, seed=seed + 1) if use_rain else None
    rain_near = build_rain_tile(w, h, count=110, length=38, angle_dx=-7, seed=seed + 2) if use_rain else None
    rain_color = np.array([190.0, 210.0, 240.0], dtype=np.float32).reshape(1, 1, 3)

    snow_far = build_snow_tile(w, h, count=140, radius=2, seed=seed + 3) if use_snow else None
    snow_near = build_snow_tile(w, h, count=75, radius=3, seed=seed + 4) if use_snow else None
    snow_color = np.array([235.0, 242.0, 255.0], dtype=np.float32).reshape(1, 1, 3)

    # [Z=2] Window Glass Reflection + Droplets
    glass_map = build_glass_reflection_map(w, h, glass_reflection)
    glass_color = np.array([215.0, 230.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    glass_drops = build_glass_droplets(window_bbox, count=26, seed=seed + 5) if use_rain else []

    # [Z=7] Interior Floating Warm Dust Motes
    motes = build_dust_motes(w, h, count=30, seed=seed + 6)
    yy, xx = np.mgrid[-3:4, -3:4]
    mote_kernel = np.exp(-(xx * xx + yy * yy) / 4.2).astype(np.float32)[:, :, None]
    mote_color = np.array([255.0, 224.0, 165.0], dtype=np.float32).reshape(1, 1, 3)

    # [Z=8] Vignette
    vignette = build_vignette(w, h, vignette_strength)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    wx1, wy1, wx2, wy2 = window_bbox
    win_h = max(1, wy2 - wy1)

    try:
        for f in range(total_frames):
            u = f / total_frames  # exact [0, 1) periodic phase

            # [Z=0] Outdoor Backdrop
            ext = backdrop.copy()

            # [Z=1] Cloud Drift (1 exact horizontal cycle)
            dx_cloud = int(round(u * w)) % w
            c_roll = np.roll(clouds, shift=dx_cloud, axis=1)
            ext = ext + (cloud_color - ext) * (c_roll * 0.22)

            # [Z=1] 4-Point Diamond Twinkling Stars
            if stars:
                for sx, sy, phase, freq, amp in stars:
                    tw = 0.5 + 0.5 * math.sin(2.0 * math.pi * freq * u + phase)
                    val = 165.0 * amp * (tw ** 2)
                    if val > 18.0:
                        ext[sy, sx] += [val * 0.9, val * 0.95, val]
                        if 1 <= sy < h - 1 and 1 <= sx < w - 1:
                            arm = val * 0.45
                            ext[sy - 1, sx] += arm
                            ext[sy + 1, sx] += arm
                            ext[sy, sx - 1] += arm
                            ext[sy, sx + 1] += arm

            # [Z=1] Falling 2-Layer Rain or Snow (strictly behind room_fg!)
            if use_rain and rain_far is not None and rain_near is not None:
                r_far = np.roll(rain_far, shift=(int(round(u * h * 4)) % h, 0), axis=(0, 1))
                r_near = np.roll(rain_near, shift=(int(round(u * h * 7)) % h, int(round(-u * w)) % w), axis=(0, 1))
                r_a = np.clip(r_far * 0.26 + r_near * 0.38, 0.0, 0.62)[:, :, None]
                ext = ext + (rain_color - ext * 0.25) * r_a
            elif use_snow and snow_far is not None and snow_near is not None:
                s_far = np.roll(snow_far, shift=(int(round(u * h * 1)) % h, int(round(math.sin(2 * math.pi * u) * 18))), axis=(0, 1))
                s_near = np.roll(snow_near, shift=(int(round(u * h * 2)) % h, int(round(math.cos(2 * math.pi * u) * 28))), axis=(0, 1))
                s_a = np.clip(s_far * 0.35 + s_near * 0.55, 0.0, 0.78)[:, :, None]
                ext = ext + (snow_color - ext) * s_a

            # [Z=2] Window Glass Reflection + Droplets
            if glass_reflection > 0.0:
                ext = ext + (glass_color - ext) * glass_map
            if glass_drops:
                for d in glass_drops:
                    dx = int(d["x"])
                    dy = wy1 + int((d["y0"] - wy1 + u * win_h * d["speed_cycles"]) % win_h)
                    if wy1 + 2 <= dy < wy2 - 2 and wx1 + 2 <= dx < wx2 - 2:
                        ext[dy - 1 : dy + 2, dx - 1 : dx + 2] += 85.0 * d["alpha"]

            # [Z=3] Alpha-Composite Foreground Room & Character over Exterior
            frame = room_rgb_tinted * room_alpha + ext * inv_room_alpha

            # [Z=4] Timed Eye-Blink Overlay
            b_op = float(blink_schedule[f])
            if b_op > 0.0 and blink_rgb is not None and blink_alpha is not None:
                eff_a = blink_alpha * b_op
                frame = blink_rgb * eff_a + frame * (1.0 - eff_a)

            # [Z=5] Localized Rising Coffee/Tea Steam (Screen Blend)
            for grid in steam_grids:
                s_a = render_steam_patch(grid, u)
                patch = frame[grid["y1"] : grid["y2"], grid["x1"] : grid["x2"]]
                frame[grid["y1"] : grid["y2"], grid["x1"] : grid["x2"]] = patch + (steam_color - patch) * s_a

            # [Z=6] Warm Lamp / Fireplace Breathing Glow
            pulse = 0.55 + 0.33 * math.sin(2.0 * math.pi * glow_c1 * u) + 0.12 * math.sin(2.0 * math.pi * glow_c2 * u + 0.7)
            frame = frame + glow_layer * pulse

            # [Z=7] Interior Floating Warm Dust Motes
            for m in motes:
                mx = int((m["x0"] + m["sway_amp"] * math.sin(2.0 * math.pi * m["sway_freq"] * u + m["phase"])) % w)
                my = int((m["y0"] - u * h) % h)
                fade = 0.55 + 0.45 * math.sin(2.0 * math.pi * u + m["phase"])
                if 3 <= mx < w - 3 and 3 <= my < h - 3:
                    frame[my - 3 : my + 4, mx - 3 : mx + 4] += mote_kernel * mote_color * (m["alpha"] * fade)

            # [Z=8] Vignette + Subtle Film Grain
            frame = frame * vignette
            if grain_strength > 0.0:
                frame = frame + rng.normal(0.0, grain_strength, size=(h, w, 1)).astype(np.float32)

            frame_u8 = np.clip(frame, 0.0, 255.0).astype(np.uint8)

            # [Z=8] Optional Cosine Micro-Zoom (1.000 -> 1.005 -> 1.000)
            if zoom_strength > 0.0:
                z = 1.0 + zoom_strength * 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
                frame_u8 = apply_cosine_zoom(frame_u8, z)

            proc.stdin.write(frame_u8.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret} while rendering {out_mp4}")

    print(f"[DONE] Rendered {out_mp4} ({loop_sec}s @ {fps}fps, weather={weather_fx}) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lofi Rig Studio — Layered 2D Seamless Loop Compositor")
    parser.add_argument("--rig-dir", type=Path, required=True, help="Master Rig directory containing room_fg.png, rig.json, etc.")
    parser.add_argument("--backdrop", type=Path, required=True, help="16:9 exterior backdrop PNG/JPG")
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    parser.add_argument("--weather", choices=["auto", "rain", "snow", "clear_stars", "clouds_only"], default="rain")
    parser.add_argument("--loop-sec", type=int, default=16)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--zoom", type=float, default=0.005, help="Cosine micro-zoom amplitude (0.0 to disable)")
    parser.add_argument("--grain", type=float, default=2.2, help="Subtle film grain std-dev (0.0 to disable)")
    parser.add_argument("--vignette", type=float, default=0.18, help="Vignette strength (0.0 to disable)")
    parser.add_argument("--glass-reflection", type=float, default=0.06, help="Window glass sheen opacity")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    composite_loop(
        rig_dir=args.rig_dir,
        backdrop_path=args.backdrop,
        out_mp4=args.out,
        weather_fx=args.weather,
        loop_sec=args.loop_sec,
        fps=args.fps,
        zoom_strength=args.zoom,
        grain_strength=args.grain,
        vignette_strength=args.vignette,
        glass_reflection=args.glass_reflection,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
