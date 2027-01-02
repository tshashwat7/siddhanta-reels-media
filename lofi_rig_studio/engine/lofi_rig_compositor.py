#!/usr/bin/env python3
"""Lofi Rig Studio — Layered 2D Z-Order Compositor (v2.1: Silhouette Leaf Sway, 2-Layer Clouds, Dark Night Grade, Steam).

Composites a 16s or 20s seamless 1080p loop @ 24fps in strict Z-order:
  [Z=0] Swappable Outdoor Backdrop Vista (night-graded + exterior foliage/silhouette breeze sway)
  [Z=1] Exterior Weather & Sky Motion (2-layer drifting storm/moonlit clouds, valley mist, 4-pt stars, 2-layer rain/snow)
  [Z=2] Window Glass Layer (subtle 6% reflection + optional glass rain droplets)
  [Z=3] Foreground Room & Character (room_fg.png RGBA, auto-tinted + optional indoor foliage_mask.png sway)
  [Z=4] Timed Eye-Blink Overlay (blink_patch.png with 1-frame 50% feathering)
  [Z=5] Localized Rising Coffee/Tea Steam (bilinear shimmer warp + multi-wisp rising plume)
  [Z=6] Warm Lamp / Fireplace Breathing Glow & Gentle Flicker (driven by glow_mask.png)
  [Z=7] Interior Floating Warm Dust Motes
  [Z=8] Subtle Film Grain + Vignette + Optional Cosine Micro-Zoom
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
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


def grade_exterior_backdrop(
    backdrop: np.ndarray,
    brightness: float = 0.68,
    gamma: float = 1.35,
) -> np.ndarray:
    """Deepen bright AI skies into moody night tones while keeping moon & distant lights bright."""
    if abs(brightness - 1.0) < 1e-3 and abs(gamma - 1.0) < 1e-3:
        return backdrop
    norm = np.clip(backdrop / 255.0, 0.0, 1.0)
    darkened = (norm ** gamma) * brightness
    lum = 0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]
    hl_keep = np.clip((lum - 0.62) / 0.30, 0.0, 1.0)[:, :, None]
    graded = darkened * (1.0 - hl_keep) + norm * hl_keep
    return np.clip(graded * 255.0, 0.0, 255.0).astype(np.float32)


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
    lum = max(1.0, float(mean_rgb.mean()))
    norm_tint = np.clip(mean_rgb / lum, 0.72, 1.32)
    mult = (1.0 - strength) + strength * norm_tint
    return mult.reshape(1, 1, 3).astype(np.float32)


def build_exterior_foliage_mask(backdrop: np.ndarray, window_bbox: list[int]) -> np.ndarray:
    """Detect both dark green foliage AND near-black palm/tree silhouettes in the lower window."""
    h, w, _ = backdrop.shape
    x1, y1, x2, y2 = window_bbox
    r, g, b = backdrop[:, :, 0], backdrop[:, :, 1], backdrop[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Greenish foliage  2. Very dark backlit palm/tree silhouettes (excludes bright lights & sky)
    greenish = np.clip((g - r + 14.0) / 28.0, 0.0, 1.0)
    dark_sil = np.clip((48.0 - lum) / 36.0, 0.0, 1.0)
    not_bright = np.clip((105.0 - lum) / 45.0, 0.0, 1.0)
    raw = np.maximum(greenish * not_bright, dark_sil)

    # Restrict softly to lower 52% of window_bbox (leaves, palms, hillside trees)
    yy = np.arange(h, dtype=np.float32)[:, None]
    split_y = y1 + (y2 - y1) * 0.48
    vert_mask = np.clip((yy - split_y) / max(1.0, (y2 - y1) * 0.12), 0.0, 1.0)
    raw = raw * vert_mask

    mask_im = Image.fromarray(np.clip(raw * 255.0, 0, 255).astype(np.uint8), mode="L")
    mask_im = mask_im.filter(ImageFilter.GaussianBlur(radius=6))
    mask = np.asarray(mask_im, dtype=np.float32) / 255.0
    return np.clip((mask - 0.10) / 0.50, 0.0, 1.0)[:, :, None]


def apply_horizontal_sway(
    img: np.ndarray,
    mask: np.ndarray,
    u: float,
    amp_px: float,
    ys_idx: np.ndarray,
    xs_grid: np.ndarray,
    row_phase: np.ndarray,
    cycles: float = 2.0,
) -> np.ndarray:
    """Vectorized sub-pixel horizontal breeze sway strictly inside mask."""
    w = img.shape[1]
    dx_row = amp_px * np.sin(2.0 * math.pi * cycles * u + row_phase)
    dx_i = np.floor(dx_row).astype(np.int32)
    frac = (dx_row - dx_i).astype(np.float32)[:, None, None]
    x0 = np.clip(xs_grid[None, :] - dx_i[:, None], 0, w - 1)
    x1 = np.clip(x0 - 1, 0, w - 1)
    swayed = img[ys_idx, x0] * (1.0 - frac) + img[ys_idx, x1] * frac
    return img * (1.0 - mask) + swayed * mask


def build_storm_cloud_tile(width: int, height: int, seed: int) -> np.ndarray:
    """Tileable dark moody storm clouds in the upper 52% of the sky."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(32):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(int(height * 0.04), int(height * 0.44)))
        rx = int(rng.integers(150, 360))
        ry = int(rng.integers(32, 85))
        val = int(rng.integers(95, 200))
        for ox in (-width, 0, width):
            draw.ellipse([cx + ox - rx, cy - ry, cx + ox + rx, cy + ry], fill=val)
    im = im.filter(ImageFilter.GaussianBlur(radius=32))
    return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def build_moonlit_cloud_rim_tile(width: int, height: int, window_bbox: list[int], seed: int) -> np.ndarray:
    """Fast-moving soft silver-blue moonlit cloud wisps in the upper 40% of window_bbox."""
    rng = np.random.default_rng(seed)
    _, y1, _, y2 = window_bbox
    win_h = max(1, y2 - y1)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(22):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(int(y1 + win_h * 0.04), int(y1 + win_h * 0.40)))
        rx = int(rng.integers(110, 270))
        ry = int(rng.integers(18, 46))
        val = int(rng.integers(75, 165))
        for ox in (-width, 0, width):
            draw.ellipse([cx + ox - rx, cy - ry, cx + ox + rx, cy + ry], fill=val)
    im = im.filter(ImageFilter.GaussianBlur(radius=24))
    return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def build_valley_mist_tile(width: int, height: int, window_bbox: list[int], seed: int) -> np.ndarray:
    """Tileable soft monsoon mist banks drifting across the lower hills/valley."""
    rng = np.random.default_rng(seed)
    _, y1, _, y2 = window_bbox
    win_h = max(1, y2 - y1)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(18):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(int(y1 + win_h * 0.50), int(y1 + win_h * 0.92)))
        rx = int(rng.integers(180, 420))
        ry = int(rng.integers(24, 58))
        val = int(rng.integers(70, 155))
        for ox in (-width, 0, width):
            draw.ellipse([cx + ox - rx, cy - ry, cx + ox + rx, cy + ry], fill=val)
    im = im.filter(ImageFilter.GaussianBlur(radius=38))
    return (np.asarray(im, dtype=np.float32) / 255.0)[:, :, None]


def build_star_kernel(radius: int = 4) -> np.ndarray:
    """Crisp 4-point diamond star flare kernel that survives 1080p H.264 compression."""
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy)
    core = np.exp(-(dist * dist) / max(1.0, (radius * 0.30) ** 2))
    ray_h = np.exp(-(yy * yy) / 0.75) * np.exp(-np.abs(xx) / max(1.0, radius * 0.45))
    ray_v = np.exp(-(xx * xx) / 0.75) * np.exp(-np.abs(yy) / max(1.0, radius * 0.45))
    return np.clip(core + 0.55 * (ray_h + ray_v), 0.0, 1.0).astype(np.float32)[:, :, None]


def build_exterior_stars(
    backdrop: np.ndarray,
    window_bbox: list[int],
    rng: np.random.Generator,
    count: int = 48,
) -> list[tuple[int, int, float, int, float]]:
    """Sample 4-point twinkling star positions strictly in dark upper exterior sky."""
    x1, y1, x2, y2 = window_bbox
    sub = backdrop[y1:y2, x1:x2]
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    sky = lum < 95.0
    sky[int(sky.shape[0] * 0.55) :, :] = False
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
        amp = float(rng.uniform(0.55, 1.0))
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
        alpha = int(rng.integers(95, 215))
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
    """Precompute coordinate grids for visible rising steam + heat-shimmer inside emitter box."""
    cx = int(emitter["x"])
    cy = int(emitter["y"])
    ew = max(36, int(emitter.get("width", 110)))
    eh = max(72, int(emitter.get("height", 200)))
    x1 = max(0, cx - ew // 2)
    x2 = min(width, cx + ew // 2)
    y1 = max(0, cy - eh)
    y2 = min(height, cy)
    bh, bw = y2 - y1, x2 - x1
    yn = np.linspace(1.0, 0.0, bh, dtype=np.float32)[:, None]  # 0 at mug rim, 1 at top
    xn = np.linspace(-1.0, 1.0, bw, dtype=np.float32)[None, :]
    v_env = np.maximum(0.0, np.sin(np.clip(yn, 0.0, 1.0) * math.pi)) ** 0.72
    spread = 0.36 + 0.44 * yn
    h_env = np.exp(-((xn / spread) ** 2) * 2.0)
    return {
        "x1": x1, "x2": x2, "y1": y1, "y2": y2,
        "bh": bh, "bw": bw,
        "p_ys": np.arange(bh, dtype=np.int32)[:, None],
        "p_xs": np.arange(bw, dtype=np.int32)[None, :],
        "xn": xn, "yn": yn,
        "env": (v_env * h_env).astype(np.float32),
        "opacity": float(emitter.get("opacity", 0.55)),
    }


def apply_animated_steam(frame: np.ndarray, grid: dict[str, Any], u: float, steam_color: np.ndarray) -> None:
    """Apply smooth bilinear curling shimmer + 3 rising seamless steam wisps directly onto frame."""
    y1, y2, x1, x2 = grid["y1"], grid["y2"], grid["x1"], grid["x2"]
    patch = frame[y1:y2, x1:x2]
    xn, yn = grid["xn"], grid["yn"]

    # 1. Smooth bilinear heat-shimmer warp (curls any painted steam baked into room_fg.png)
    shift_f = 5.5 * np.sin(2.0 * math.pi * (yn * 1.8 - 2.0 * u)) * grid["env"]
    sx_f = np.clip(grid["p_xs"].astype(np.float32) - shift_f, 0.0, float(grid["bw"] - 1))
    sx0 = np.floor(sx_f).astype(np.int32)
    sx1 = np.minimum(sx0 + 1, grid["bw"] - 1)
    wx = (sx_f - sx0)[:, :, None]
    shimmer = patch[grid["p_ys"], sx0] * (1.0 - wx) + patch[grid["p_ys"], sx1] * wx
    env_sh = np.clip(grid["env"] * 1.15, 0.0, 0.92)[:, :, None]
    patch = patch * (1.0 - env_sh) + shimmer * env_sh

    # 2. Three rising, curling wisps with exact integer cycle counts (2, 3, 4)
    w1 = np.exp(-(((xn - 0.28 * np.sin(2.0 * math.pi * (yn * 1.4 - 2.0 * u))) / 0.25) ** 2))
    w1 *= 0.45 + 0.55 * np.sin(2.0 * math.pi * (yn * 1.5 - 2.0 * u))
    w2 = np.exp(-(((xn + 0.30 * np.sin(2.0 * math.pi * (yn * 1.8 - 3.0 * u + 0.35))) / 0.28) ** 2))
    w2 *= 0.45 + 0.55 * np.sin(2.0 * math.pi * (yn * 2.0 - 3.0 * u + 0.6))
    w3 = np.exp(-(((xn - 0.18 * np.cos(2.0 * math.pi * (yn * 2.2 - 4.0 * u + 0.15))) / 0.22) ** 2))
    w3 *= 0.45 + 0.55 * np.cos(2.0 * math.pi * (yn * 1.6 - 4.0 * u))

    boosted_op = min(0.95, grid["opacity"] * 1.85)
    density = (0.55 * w1 + 0.45 * w2 + 0.35 * w3) * grid["env"] * boosted_op
    s_a = np.clip(density, 0.0, 0.85)[:, :, None].astype(np.float32)

    frame[y1:y2, x1:x2] = patch + (steam_color - patch) * s_a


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
    exterior_brightness: float = 0.68,
    exterior_gamma: float = 1.35,
    exterior_leaf_sway: float = 10.0,
    seed: int = 42,
) -> None:
    cfg = json.loads((rig_dir / "rig.json").read_text(encoding="utf-8"))
    w, h = int(cfg["resolution"][0]), int(cfg["resolution"][1])
    window_bbox = [int(v) for v in cfg["window_bbox"]]
    total_frames = fps * loop_sec
    rng = np.random.default_rng(seed)

    # Precompute grids for smooth palm-frond / foliage breeze sway (long 240px bend wavelength)
    ys_idx = np.arange(h, dtype=np.int32)[:, None]
    xs_grid = np.arange(w, dtype=np.int32)
    row_phase = (np.arange(h, dtype=np.float32) / 240.0) * 2.0 * math.pi

    # [Z=0] Outdoor Backdrop + Night-Grade Darkening + Exterior Foliage/Silhouette Sway Mask
    backdrop_raw = load_rgb(backdrop_path, (w, h))
    backdrop = grade_exterior_backdrop(backdrop_raw, brightness=exterior_brightness, gamma=exterior_gamma)
    ext_foliage_mask = build_exterior_foliage_mask(backdrop_raw, window_bbox)
    has_ext_foliage = exterior_leaf_sway > 0.0 and float(ext_foliage_mask.mean()) > 0.002

    # [Z=3] Foreground Room & Character + Automatic Ambient Color-Temp Match
    room_rgb, room_alpha = load_rgba(rig_dir / "room_fg.png", (w, h))
    amb_cfg = cfg.get("ambient_color_match", {})
    amb_strength = float(amb_cfg.get("strength", 0.14)) if amb_cfg.get("enabled", True) else 0.0
    amb_mult = compute_ambient_tint(backdrop, window_bbox, amb_strength)
    room_rgb_tinted = np.clip(room_rgb * amb_mult, 0.0, 255.0)
    inv_room_alpha = 1.0 - room_alpha

    # Optional indoor foliage_mask.png sway
    fol_cfg = cfg.get("foliage_sway", {})
    indoor_foliage_mask = None
    indoor_foliage_amp = float(fol_cfg.get("amplitude_px", 4.0))
    if fol_cfg.get("enabled", False):
        fol_path = rig_dir / str(fol_cfg.get("mask_file", "foliage_mask.png"))
        if fol_path.is_file():
            indoor_foliage_mask = load_mask_l(fol_path, (w, h))

    # [Z=4] Eye-Blink Patch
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
    steam_color = np.array([245.0, 240.0, 232.0], dtype=np.float32).reshape(1, 1, 3)

    # [Z=6] Warm Lamp / Fireplace Glow Mask
    glow_cfg = cfg.get("glow", {})
    glow_mask = load_mask_l(rig_dir / str(glow_cfg.get("mask_file", "glow_mask.png")), (w, h))
    glow_tint = (np.array(glow_cfg.get("tint_rgb", [255, 196, 118]), dtype=np.float32) / 255.0).reshape(1, 1, 3)
    glow_strength = float(glow_cfg.get("strength", 0.34))
    glow_c1 = int(glow_cfg.get("primary_cycles", 2))
    glow_c2 = int(glow_cfg.get("secondary_cycles", 5))
    glow_layer = glow_mask * glow_tint * (255.0 * glow_strength)

    # [Z=1] Exterior Weather, 2-Layer Storm/Moonlit Clouds, Valley Mist & 4-Point Stars
    use_rain = weather_fx in ("auto", "rain")
    use_snow = weather_fx == "snow"
    use_stars = weather_fx in ("auto", "clear_stars", "rain", "snow")

    storm_clouds = build_storm_cloud_tile(w, h, seed=seed + 10)
    storm_cloud_color = np.array([10.0, 15.0, 30.0], dtype=np.float32).reshape(1, 1, 3)
    moonlit_clouds = build_moonlit_cloud_rim_tile(w, h, window_bbox, seed=seed + 12)
    moonlit_cloud_color = np.array([150.0, 178.0, 215.0], dtype=np.float32).reshape(1, 1, 3)
    valley_mist = build_valley_mist_tile(w, h, window_bbox, seed=seed + 11)
    valley_mist_color = np.array([140.0, 165.0, 198.0], dtype=np.float32).reshape(1, 1, 3)

    stars = build_exterior_stars(backdrop, window_bbox, rng, count=48) if use_stars else []
    star_kernel = build_star_kernel(radius=4)
    star_color = np.array([225.0, 238.0, 255.0], dtype=np.float32).reshape(1, 1, 3)

    rain_far = build_rain_tile(w, h, count=220, length=26, angle_dx=-4, seed=seed + 1) if use_rain else None
    rain_near = build_rain_tile(w, h, count=125, length=42, angle_dx=-8, seed=seed + 2) if use_rain else None
    rain_color = np.array([195.0, 215.0, 245.0], dtype=np.float32).reshape(1, 1, 3)

    snow_far = build_snow_tile(w, h, count=140, radius=2, seed=seed + 3) if use_snow else None
    snow_near = build_snow_tile(w, h, count=75, radius=3, seed=seed + 4) if use_snow else None
    snow_color = np.array([235.0, 242.0, 255.0], dtype=np.float32).reshape(1, 1, 3)

    # [Z=2] Window Glass Reflection + Droplets
    glass_map = build_glass_reflection_map(w, h, glass_reflection)
    glass_color = np.array([215.0, 230.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    glass_drops = build_glass_droplets(window_bbox, count=28, seed=seed + 5) if use_rain else []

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

            # [Z=0] Outdoor Backdrop + Exterior Palm/Tree Silhouette Breeze Sway
            if has_ext_foliage:
                ext = apply_horizontal_sway(
                    backdrop, ext_foliage_mask, u, exterior_leaf_sway, ys_idx, xs_grid, row_phase, cycles=2.0
                )
            else:
                ext = backdrop.copy()

            # [Z=1] 2-Layer Storm + Moonlit Clouds & Drifting Valley Mist
            dx_cloud = int(round(u * w)) % w
            c_roll = np.roll(storm_clouds, shift=dx_cloud, axis=1)
            ext = ext * (1.0 - c_roll * 0.58) + storm_cloud_color * (c_roll * 0.58)

            dx_moon_cloud = int(round(u * w * 2)) % w
            mc_roll = np.roll(moonlit_clouds, shift=dx_moon_cloud, axis=1)
            ext = ext + (moonlit_cloud_color - ext) * (mc_roll * 0.24)

            dx_mist = int(round(-u * w)) % w
            m_roll = np.roll(valley_mist, shift=dx_mist, axis=1)
            ext = ext + (valley_mist_color - ext) * (m_roll * 0.20)

            # [Z=1] 4-Point Diamond Twinkling Stars
            if stars:
                for sx, sy, phase, freq, amp in stars:
                    if 4 <= sy < h - 4 and 4 <= sx < w - 4:
                        tw = 0.5 + 0.5 * math.sin(2.0 * math.pi * freq * u + phase)
                        strength = amp * (0.18 + 0.82 * (tw ** 2.2))
                        if strength > 0.14:
                            ext[sy - 4 : sy + 5, sx - 4 : sx + 5] += star_kernel * star_color * strength

            # [Z=1] Falling 2-Layer Rain or Snow (strictly behind room_fg!)
            if use_rain and rain_far is not None and rain_near is not None:
                r_far = np.roll(rain_far, shift=(int(round(u * h * 4)) % h, 0), axis=(0, 1))
                r_near = np.roll(rain_near, shift=(int(round(u * h * 7)) % h, int(round(-u * w)) % w), axis=(0, 1))
                r_a = np.clip(r_far * 0.30 + r_near * 0.44, 0.0, 0.68)[:, :, None]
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
                        ext[dy - 1 : dy + 2, dx - 1 : dx + 2] += 90.0 * d["alpha"]

            # [Z=3] Alpha-Composite Foreground Room & Character over Exterior
            fg = room_rgb_tinted
            if indoor_foliage_mask is not None:
                fg = apply_horizontal_sway(
                    fg, indoor_foliage_mask, u, indoor_foliage_amp, ys_idx, xs_grid, row_phase, cycles=2.0
                )
            frame = fg * room_alpha + ext * inv_room_alpha

            # [Z=4] Timed Eye-Blink Overlay
            b_op = float(blink_schedule[f])
            if b_op > 0.0 and blink_rgb is not None and blink_alpha is not None:
                eff_a = blink_alpha * b_op
                frame = blink_rgb * eff_a + frame * (1.0 - eff_a)

            # [Z=5] Localized Rising Coffee/Tea Steam (Shimmer + Multi-Wisp Plume)
            for grid in steam_grids:
                apply_animated_steam(frame, grid, u, steam_color)

            # [Z=6] Warm Lamp / Fireplace Breathing Glow & Gentle Flicker
            breath = (
                0.68 * math.sin(2.0 * math.pi * max(glow_c1, 3) * u)
                + 0.20 * math.sin(2.0 * math.pi * max(glow_c2, 7) * u + 0.7)
                + 0.12 * math.cos(2.0 * math.pi * 11 * u + 1.4)
            )
            if breath < 0.0:
                frame = frame * (1.0 - glow_mask * (0.18 * (-breath)))
            else:
                frame = frame + glow_layer * (1.55 * breath)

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

    print(
        f"[DONE] Rendered {out_mp4} ({loop_sec}s @ {fps}fps, weather={weather_fx}, "
        f"ext_leaf_sway={'on' if has_ext_foliage else 'off'}) in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lofi Rig Studio — Layered 2D Seamless Loop Compositor v2.1")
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
    parser.add_argument("--exterior-brightness", type=float, default=0.68, help="Night-grade exterior brightness multiplier (1.0 = raw)")
    parser.add_argument("--exterior-gamma", type=float, default=1.35, help="Night-grade exterior gamma curve (1.0 = raw)")
    parser.add_argument("--exterior-leaf-sway", type=float, default=10.0, help="Exterior palm/tree breeze sway in px (0.0 to disable)")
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
        exterior_brightness=args.exterior_brightness,
        exterior_gamma=args.exterior_gamma,
        exterior_leaf_sway=args.exterior_leaf_sway,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
