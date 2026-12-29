#!/usr/bin/env python3
"""Katha Video Studio — Manifest-driven FLUX.2 Klein 4B + FFmpeg 1080p renderer."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

FPS = 30
WIDTH = 1920
HEIGHT = 1080


def prepare_anchor(path: Path, max_side: int = 768) -> tuple[bytes, str]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"


def generate_scene_image(
    prompt: str,
    anchor_path: Path | None = None,
    timeout: int = 180,
) -> bytes:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")

    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}"}

    files: dict[str, Any] = {
        "prompt": (None, prompt),
        "width": (None, "1024"),
        "height": (None, "576"),
        "steps": (None, "4"),
    }
    if anchor_path and anchor_path.is_file():
        img_bytes, mime = prepare_anchor(anchor_path)
        files["image"] = ("anchor.png", img_bytes, mime)

    r = requests.post(url, headers=headers, files=files, timeout=timeout)
    if not r.ok:
        raise RuntimeError(f"Cloudflare HTTP {r.status_code}: {r.text[:800]}")

    if "image/" in r.headers.get("content-type", ""):
        return r.content

    payload = r.json()
    if not payload.get("success", True):
        raise RuntimeError(f"Cloudflare API error: {payload}")
    result = payload.get("result", {})
    encoded = result.get("image") or result.get("data")
    if isinstance(encoded, list) and encoded:
        encoded = encoded[0]
    if not encoded:
        raise RuntimeError(f"Unexpected Cloudflare response keys: {list(result.keys())}")
    if isinstance(encoded, str) and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[1]
    return base64.b64decode(encoded)


def save_clean_png(raw_bytes: bytes, dest: Path) -> str:
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.save(dest, format="PNG", optimize=True)
        return f"{im.width}x{im.height}"


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        s += 1
        cs = 0
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_ass_subtitles(scenes: list[dict[str, Any]], dest: Path) -> None:
    """Create styled Devanagari ASS subtitles synced to voice_manifest.json."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Devanagari,54,&H00F2F7FF,&H000000FF,&H00141010,&H80000000,1,0,0,0,100,100,0,0,1,3,2,2,120,120,68,1
Style: Shloka,Noto Sans Devanagari,58,&H0080E5FF,&H000000FF,&H00141010,&H80000000,1,0,0,0,100,100,0,0,1,3,2,2,120,120,68,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for sc in scenes:
        text = str(sc.get("text", "")).strip().replace("\n", "\\N")
        if not text:
            continue
        style = "Shloka" if sc.get("act") == "shloka" else "Default"
        start = _fmt_ass_time(float(sc["start"]))
        end = _fmt_ass_time(float(sc["end"]))
        lines.append(f"Dialogue: 0,{start},{end},{style},,0,0,0,,{text}\n")
    dest.write_text("".join(lines), encoding="utf-8")


def render_animated_scene(
    img_path: Path,
    out_mp4: Path,
    duration_sec: float,
    motion_idx: int,
) -> None:
    """Render one 1080p 30fps Ken Burns clip with alternating camera movement."""
    frames = max(1, int(round(duration_sec * FPS)))
    mode = motion_idx % 4
    if mode == 0:
        # Slow zoom-in centered
        zp = f"zoompan=z='min(zoom+0.00045,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif mode == 1:
        # Slow zoom-out centered
        zp = f"zoompan=z='if(eq(on,1),1.12,max(zoom-0.00045,1.0))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif mode == 2:
        # Gentle pan left-to-right at 1.08x zoom
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    else:
        # Gentle pan right-to-left at 1.08x zoom
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"

    vf = (
        f"scale=2400:1350:force_original_aspect_ratio=increase,"
        f"crop=2400:1350,{zp},setsar=1,format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-loop", "1", "-i", str(img_path),
        "-vf", vf,
        "-t", f"{duration_sec:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def build_final_audio(
    voice_wav: Path,
    out_audio: Path,
    total_dur: float,
    manifest: dict[str, Any],
    drone_path: Path | None,
) -> None:
    """Apply subtle sanctum reverb, optional ducked tanpura drone, and -14 LUFS loudnorm."""
    reverb = manifest.get("voice_physics", {}).get("recommended_reverb", {})
    pre_delay = int(reverb.get("pre_delay_ms", 35))
    wet = float(reverb.get("wet", 0.22))
    echo_decay = min(0.35, max(0.10, round(wet * 0.75, 2)))
    voice_chain = f"aecho=0.85:0.88:{pre_delay}:{echo_decay}"

    if drone_path and drone_path.is_file():
        filter_complex = (
            f"[0:a]{voice_chain},asplit=2[v_mix][v_sc];"
            f"[1:a]atrim=0:{total_dur:.3f},volume=0.14,afade=t=in:st=0:d=1.5,"
            f"afade=t=out:st={max(0.0, total_dur - 2.0):.3f}:d=2.0[drone];"
            f"[drone][v_sc]sidechaincompress=threshold=0.02:ratio=3.5:attack=35:release=450[drone_ducked];"
            f"[v_mix][drone_ducked]amix=inputs=2:duration=first:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[outa]"
        )
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-i", str(voice_wav),
            "-stream_loop", "-1", "-i", str(drone_path),
            "-filter_complex", filter_complex,
            "-map", "[outa]", "-ar", "48000", "-ac", "2",
            "-c:a", "aac", "-b:a", "192k", str(out_audio),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-i", str(voice_wav),
            "-af", f"{voice_chain},loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ar", "48000", "-ac", "2",
            "-c:a", "aac", "-b:a", "192k", str(out_audio),
        ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Katha Video Studio — 1080p YouTube Builder")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to voice_manifest.json")
    parser.add_argument("--prompts", type=Path, required=True, help="Path to visual_prompts.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--anchor", type=Path, default=None, help="Optional style anchor PNG")
    parser.add_argument("--drone", type=Path, default=None, help="Optional looping tanpura drone audio")
    parser.add_argument("--overwrite-images", action="store_true", help="Regenerate existing scene images")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    voice_wav = args.manifest.parent / manifest["audio"]["file"]
    if not voice_wav.is_file():
        sys.exit(f"Missing dry vocal file: {voice_wav}")

    prompts_cfg = json.loads(args.prompts.read_text(encoding="utf-8"))
    style_prefix = str(prompts_cfg.get("style_prefix", "")).strip()
    negative = str(prompts_cfg.get("negative_prompt", "")).strip()
    prompt_map: dict[str, str] = prompts_cfg.get("scenes", {})

    scenes = manifest.get("scenes", [])
    if not scenes:
        sys.exit("voice_manifest.json contains no scenes.")

    total_dur = float(manifest["audio"]["duration_sec"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate (or reuse) 16:9 illustrations via Cloudflare FLUX.2 Klein 4B
    scene_images: list[Path] = []
    for idx, sc in enumerate(scenes, 1):
        tag = sc["tag"]
        img_dest = frames_dir / f"{idx:02d}_{tag}.png"
        if img_dest.exists() and not args.overwrite_images:
            print(f"[{idx}/{len(scenes)}] Reuse frame: {img_dest.name}", flush=True)
            scene_images.append(img_dest)
            continue

        scene_desc = prompt_map.get(tag) or f"Serene Indian devotional storybook scene illustrating: {sc['text']}"
        full_prompt = f"{style_prefix} {scene_desc}".strip()
        if negative:
            full_prompt += f" Avoid: {negative}"

        print(f"[{idx}/{len(scenes)}] Generating FLUX.2 Klein 4B frame for [{tag}]...", flush=True)
        raw = generate_scene_image(full_prompt, anchor_path=args.anchor)
        dims = save_clean_png(raw, img_dest)
        print(f"   OK -> {img_dest.name} ({dims})", flush=True)
        scene_images.append(img_dest)
        if idx < len(scenes):
            time.sleep(2.0)

    # 2. Compute exact scene cut boundaries aligned to pause midpoints
    cuts = [0.0]
    for i in range(len(scenes) - 1):
        mid = (float(scenes[i]["end"]) + float(scenes[i + 1]["start"])) / 2.0
        cuts.append(round(mid, 3))
    cuts.append(round(total_dur, 3))

    nom_durs = [max(1.0, cuts[i + 1] - cuts[i]) for i in range(len(scenes))]
    fade_sec = min(0.85, min(nom_durs) / 3.0) if len(scenes) > 1 else 0.0

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)

        # 3. Render individual Ken Burns animated scene clips
        clip_paths: list[Path] = []
        for i, (img_path, nom_dur) in enumerate(zip(scene_images, nom_durs)):
            clip_dur = nom_dur + (fade_sec if i < len(scenes) - 1 else 0.0)
            clip_mp4 = work / f"clip_{i:02d}.mp4"
            print(f"[{i + 1}/{len(scenes)}] Animating {img_path.name} ({clip_dur:.2f}s)...", flush=True)
            render_animated_scene(img_path, clip_mp4, clip_dur, motion_idx=i)
            clip_paths.append(clip_mp4)

        # 4. Write Devanagari ASS subtitles & finish broadcast audio
        ass_path = work / "captions.ass"
        write_ass_subtitles(scenes, ass_path)

        master_audio = work / "master_audio.m4a"
        print("Mastering audio (sanctum reverb + -14.0 LUFS)...", flush=True)
        build_final_audio(voice_wav, master_audio, total_dur, manifest, args.drone)

        # 5. Stitch xfade timeline + burn Devanagari subtitles + mux audio
        final_mp4 = (args.out_dir / f"{manifest['job_id']}_1080p.mp4").resolve()
        inputs: list[str] = []
        for cp in clip_paths:
            inputs.extend(["-i", str(cp)])
        audio_idx = len(clip_paths)
        inputs.extend(["-i", str(master_audio)])

        filter_parts: list[str] = []
        if len(clip_paths) == 1:
            filter_parts.append("[0:v]ass=captions.ass,format=yuv420p[outv]")
        else:
            prev = "0:v"
            for i in range(1, len(clip_paths)):
                nxt = f"xf{i}"
                offset = cuts[i]
                filter_parts.append(
                    f"[{prev}][{i}:v]xfade=transition=fade:duration={fade_sec:.3f}:offset={offset:.3f}[{nxt}]"
                )
                prev = nxt
            filter_parts.append(f"[{prev}]ass=captions.ass,format=yuv420p[outv]")

        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[outv]", "-map", f"{audio_idx}:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-c:a", "copy", "-movflags", "+faststart",
            "-shortest", str(final_mp4),
        ]
        print("Rendering final 1080p YouTube MP4 with synced Devanagari captions...", flush=True)
        subprocess.run(cmd, cwd=work, check=True)

    print(f"DONE -> {final_mp4}", flush=True)


if __name__ == "__main__":
    main()
