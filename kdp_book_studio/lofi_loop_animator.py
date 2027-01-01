#!/usr/bin/env python3
"""Lofi Loop Animator — $0 CPU Seamless 1080p Animated Loops (Pillow + NumPy + FFmpeg).

Turns static Lofi PNG/JPG scenes into buttery-smooth, pixel-exact seamless loops:
  - Auto-detected warm lamp / fireplace breathing glow (pulses ONLY warm light sources)
  - Seamless procedural falling rain (optionally soft-masked to cool window/sky pixels)
  - Seamless twinkling stars in dark blue/indigo night skies
  - Seamless drifting warm dust motes / subtle embers
  - Optional jitter-free floating-point breathing micro-zoom (cosine 1.000 -> 1.008 -> 1.000)
  - Optional combined preview reel with smooth FFmpeg xfade crossfades
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_canvas(path: Path, width: int, height: int) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32)


def build_warm_glow_mask(rgb: np.ndarray, blur_radius: int = 26) -> np.ndarray:
    """Detect warm lamps, fireplaces, fairy lights, and glowing lanterns automatically."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    warmth = np.clip((r - b - 25.0) / 115.0, 0.0, 1.0)
    brightness = np.clip((r - 125.0) / 120.0, 0.0, 1.0)
    # Emphasize rich orange/gold glows without blowing out pale skin/white shirts
    raw = (warmth * brightness * np.clip((g - 60.0) / 150.0, 0.25, 1.0)) * 255.0
    mask_im = Image.fromarray(raw.astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=blur_radius))
    mask = np.asarray(mask_im, dtype=np.float32) / 255.0
    # Boost softly if scene has at least some warm light
    peak = float(mask.max())
    if peak > 0.05:
        mask = np.clip(mask / max(peak, 0.35), 0.0, 1.0)
    return mask[:, :, None]


def build_cool_window_mask(rgb: np.ndarray, blur_radius: int = 18) -> np.ndarray:
    """Softly isolate cool blue/indigo night windows and outdoor skies so rain favors glass/sky."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    cool = np.clip((b - r + 12.0) / 55.0, 0.0, 1.0)
    not_too_bright = np.clip((195.0 - lum) / 70.0, 0.0, 1.0)
    not_pitch_black = np.clip((lum - 8.0) / 25.0, 0.0, 1.0)
    raw = (cool * not_too_bright * not_pitch_black) * 255.0
    mask_im = Image.fromarray(raw.astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=blur_radius))
    mask = np.asarray(mask_im, dtype=np.float32) / 255.0
    # If scene has very little cool area (e.g. warm street), fall back to gentle full-frame rain
    if float(mask.mean()) < 0.05:
        return np.full((rgb.shape[0], rgb.shape[1], 1), 0.65, dtype=np.float32)
    return np.clip(mask * 1.15, 0.0, 1.0)[:, :, None]


def build_sky_star_points(rgb: np.ndarray, rng: np.random.Generator, count: int = 48) -> list[tuple[int, int, float, int, float]]:
    """Sample star coordinates strictly inside dark cool night-sky pixels (upper 62% of frame)."""
    h, w, _ = rgb.shape
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sky = (b > r + 6.0) & (lum > 10.0) & (lum < 105.0)
    sky[int(h * 0.62) :, :] = False
    ys, xs = np.where(sky)
    if len(xs) < 20:
        return []
    pick = rng.choice(len(xs), size=min(count, len(xs)), replace=False)
    stars = []
    for idx in pick:
        x, y = int(xs[idx]), int(ys[idx])
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        freq = int(rng.choice([1, 2, 3]))  # integer cycles per loop => 100% seamless
        amp = float(rng.uniform(0.45, 0.95))
        stars.append((x, y, phase, freq, amp))
    return stars


def build_rain_tile(width: int, height: int, count: int, length: int, angle_dx: int, seed: int) -> np.ndarray:
    """Create a tileable 2D rain streak alpha sheet that wraps cleanly across edges."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(count):
        x0 = int(rng.integers(0, width))
        y0 = int(rng.integers(0, height))
        ln = int(rng.integers(max(6, length - 10), length + 10))
        alpha = int(rng.integers(70, 185))
        dx = int(round(angle_dx * (ln / max(1, length))))
        # Draw wrapped copies so streaks crossing borders wrap seamlessly
        for ox in (-width, 0, width):
            for oy in (-height, 0, height):
                x1, y1 = x0 + ox, y0 + oy
                x2, y2 = x1 + dx, y1 + ln
                if -50 <= x1 <= width + 50 and -50 <= y1 <= height + 50:
                    draw.line((x1, y1, x2, y2), fill=alpha, width=1)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    return np.asarray(im, dtype=np.float32) / 255.0


def build_dust_motes(width: int, height: int, count: int, seed: int) -> list[dict[str, float]]:
    """Generate seamless looping warm dust motes (integer vertical/horizontal wraps)."""
    rng = np.random.default_rng(seed)
    motes = []
    for _ in range(count):
        motes.append({
            "x0": float(rng.uniform(0, width)),
            "y0": float(rng.uniform(0, height)),
            "sway_amp": float(rng.uniform(8.0, 26.0)),
            "sway_freq": float(rng.choice([1, 2])),
            "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "radius": float(rng.uniform(1.4, 3.0)),
            "alpha": float(rng.uniform(0.18, 0.45)),
        })
    return motes


def apply_cosine_zoom(rgb_u8: np.ndarray, zoom: float) -> np.ndarray:
    """Jitter-free floating-point center zoom using Pillow affine transform."""
    if zoom <= 1.00001:
        return rgb_u8
    h, w, _ = rgb_u8.shape
    inv = 1.0 / zoom
    tx = (w - w * inv) * 0.5
    ty = (h - h * inv) * 0.5
    im = Image.fromarray(rgb_u8, mode="RGB")
    zoomed = im.transform((w, h), Image.Transform.AFFINE, (inv, 0.0, tx, 0.0, inv, ty), resample=Image.Resampling.BILINEAR)
    return np.asarray(zoomed, dtype=np.uint8)


def animate_single_scene(
    img_path: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    loop_sec: int,
    effect: str,
    rain_mask_mode: str,
    zoom_strength: float,
    glow_strength: float,
) -> None:
    total_frames = fps * loop_sec
    base = load_canvas(img_path, width, height)
    seed = abs(hash(img_path.name)) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    # Precompute per-scene masks & procedural layers
    glow_mask = build_warm_glow_mask(base)
    warm_tint = np.array([1.0, 0.86, 0.62], dtype=np.float32).reshape(1, 1, 3)
    glow_delta = base * glow_mask * warm_tint * glow_strength

    use_rain = effect in ("auto", "rain_and_glow")
    use_stars = effect in ("auto", "stars_and_glow")

    rain_mask = build_cool_window_mask(base) if (use_rain and rain_mask_mode == "window") else np.ones((height, width, 1), dtype=np.float32)
    rain_far = build_rain_tile(width, height, count=210, length=24, angle_dx=-4, seed=seed + 1) if use_rain else None
    rain_near = build_rain_tile(width, height, count=115, length=38, angle_dx=-7, seed=seed + 2) if use_rain else None
    rain_color = np.array([185.0, 205.0, 235.0], dtype=np.float32).reshape(1, 1, 3)

    stars = build_sky_star_points(base, rng, count=52) if use_stars else []
    motes = build_dust_motes(width, height, count=36, seed=seed + 3)

    # Pre-build tiny Gaussian mote stamp (7x7)
    yy, xx = np.mgrid[-3:4, -3:4]
    mote_kernel = np.exp(-(xx * xx + yy * yy) / 4.2).astype(np.float32)[:, :, None]
    mote_color = np.array([255.0, 224.0, 165.0], dtype=np.float32).reshape(1, 1, 3)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f in range(total_frames):
            u = f / total_frames  # exact [0, 1) periodic phase

            # 1. Warm lamp / fireplace breathing pulse (organic dual-harmonic, exact period T)
            pulse = 0.55 + 0.35 * math.sin(2.0 * math.pi * 2.0 * u) + 0.12 * math.sin(2.0 * math.pi * 5.0 * u + 0.8)
            frame = base + glow_delta * pulse

            # 2. Seamless falling rain (exact integer height wraps: 4x & 7x over loop_sec)
            if use_rain and rain_far is not None and rain_near is not None:
                dy_far = int(round(u * height * 4)) % height
                dx_far = int(round(-u * width * 0)) % width
                dy_near = int(round(u * height * 7)) % height
                dx_near = int(round(-u * width * 1)) % width
                r_far = np.roll(rain_far, shift=(dy_far, dx_far), axis=(0, 1))
                r_near = np.roll(rain_near, shift=(dy_near, dx_near), axis=(0, 1))
                r_alpha = np.clip((r_far * 0.24 + r_near * 0.34), 0.0, 0.55)[:, :, None] * rain_mask
                # Screen-like additive blend
                frame = frame + (rain_color - frame * 0.25) * r_alpha

            # 3. Seamless twinkling stars in dark sky pixels
            if stars:
                for sx, sy, phase, freq, amp in stars:
                    tw = 0.5 + 0.5 * math.sin(2.0 * math.pi * freq * u + phase)
                    val = 155.0 * amp * (tw ** 2)
                    if val > 18.0:
                        y0, y1 = max(0, sy - 1), min(height, sy + 2)
                        x0, x1 = max(0, sx - 1), min(width, sx + 2)
                        frame[y0:y1, x0:x1, 0] += val * 0.85
                        frame[y0:y1, x0:x1, 1] += val * 0.92
                        frame[y0:y1, x0:x1, 2] += val

            # 4. Seamless floating warm dust motes (wrap vertically by 1x height or float smoothly)
            for m in motes:
                mx = int((m["x0"] + m["sway_amp"] * math.sin(2.0 * math.pi * m["sway_freq"] * u + m["phase"])) % width)
                my = int((m["y0"] - u * height) % height)
                fade = 0.55 + 0.45 * math.sin(2.0 * math.pi * u + m["phase"])
                if 3 <= mx < width - 3 and 3 <= my < height - 3:
                    a = m["alpha"] * fade
                    frame[my - 3 : my + 4, mx - 3 : mx + 4] += mote_kernel * mote_color * a

            frame_u8 = np.clip(frame, 0.0, 255.0).astype(np.uint8)

            # 5. Optional jitter-free breathing micro-zoom (exact cosine wrap)
            if zoom_strength > 0.0:
                z = 1.0 + zoom_strength * 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
                frame_u8 = apply_cosine_zoom(frame_u8, z)

            proc.stdin.write(frame_u8.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret} while rendering {out_mp4.name}")

    print(f"   OK -> {out_mp4.name} ({loop_sec}s @ {fps}fps in {time.time() - t0:.1f}s)", flush=True)


def build_preview_reel(loop_mp4s: list[Path], out_mp4: Path, loop_sec: int, fade_sec: float = 2.0) -> None:
    """Stitch all scene loops together with smooth xfade transitions for quick review."""
    if len(loop_mp4s) < 2:
        return
    inputs: list[str] = []
    for p in loop_mp4s:
        inputs.extend(["-i", str(p)])
    parts: list[str] = []
    prev = "0:v"
    cur_offset = float(loop_sec) - fade_sec
    for i in range(1, len(loop_mp4s)):
        nxt = f"xf{i}"
        parts.append(f"[{prev}][{i}:v]xfade=transition=fade:duration={fade_sec:.2f}:offset={cur_offset:.2f}[{nxt}]")
        prev = nxt
        cur_offset += float(loop_sec) - fade_sec
    parts.append(f"[{prev}]format=yuv420p[outv]")

    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        *inputs,
        "-filter_complex", ";".join(parts),
        "-map", "[outv]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"[Preview Reel] Built crossfaded reel -> {out_mp4.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lofi Loop Animator — Seamless 1080p FFmpeg Loops")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder of PNG/JPG Lofi scenes")
    parser.add_argument("--out-dir", type=Path, default=Path("out_loops"), help="Output directory for loop MP4s")
    parser.add_argument("--effect", choices=["auto", "rain_and_glow", "stars_and_glow", "cozy_glow_only"], default="auto")
    parser.add_argument("--rain-mask", choices=["window", "full"], default="window", help="Mask rain softly to cool windows or full frame")
    parser.add_argument("--loop-sec", type=int, default=16, help="Seamless loop duration in seconds (default: 16)")
    parser.add_argument("--fps", type=int, default=24, help="Framerate (24fps is classic anime Lofi & faster on CPU)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--zoom", type=float, default=0.008, help="Subtle breathing zoom amplitude (0.0 to disable)")
    parser.add_argument("--glow", type=float, default=0.36, help="Warm lamp/fire glow pulse intensity (0.0-0.6)")
    parser.add_argument("--preview-reel", action="store_true", help="Also build a crossfaded preview_reel_xfade.mp4")
    args = parser.parse_args()

    images = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        sys.exit(f"No PNG/JPG images found under {args.input_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    print(f"[Animator] Rendering {len(images)} seamless {args.loop_sec}s loops ({args.effect}, {args.width}x{args.height} @ {args.fps}fps)...", flush=True)

    for idx, img_path in enumerate(images, 1):
        out_mp4 = args.out_dir / f"loop_{idx:02d}_{img_path.stem}.mp4"
        print(f"[{idx}/{len(images)}] Animating {img_path.name}...", flush=True)
        animate_single_scene(
            img_path=img_path,
            out_mp4=out_mp4,
            width=args.width,
            height=args.height,
            fps=args.fps,
            loop_sec=args.loop_sec,
            effect=args.effect,
            rain_mask_mode=args.rain_mask,
            zoom_strength=args.zoom,
            glow_strength=args.glow,
        )
        rendered.append(out_mp4)

    if args.preview_reel and len(rendered) >= 2:
        build_preview_reel(rendered, args.out_dir / "preview_reel_xfade.mp4", loop_sec=args.loop_sec)

    print("\n[DONE] All seamless loops ready! Example 1-hour stream-loop FFmpeg command for any loop:", flush=True)
    print(f"  ffmpeg -stream_loop -1 -i {rendered[0].name} -i your_lofi_mix.wav -c:v copy -c:a aac -b:a 192k -shortest final_60min.mp4", flush=True)


if __name__ == "__main__":
    main()
