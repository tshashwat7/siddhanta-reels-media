#!/usr/bin/env python3
"""Katha Video Studio — Hybrid FLUX.2 Klein 4B + Pre-Animated Clips + FFmpeg 1080p Renderer."""

from __future__ import annotations

import argparse
import base64
import hashlib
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

DEFAULT_STYLE_PREFIX = (
    "Warm Indian devotional storybook illustration, painterly gouache and golden temple lighting, "
    "rich traditional colors, serene spiritual atmosphere, 16:9 widescreen composition."
)
DEFAULT_NEGATIVE = (
    "text, letters, watermark, logo, subtitles, distorted faces, extra fingers, "
    "modern buildings, 3D CGI, harsh neon"
)


def _cf_credentials() -> tuple[str, str]:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")
    return account_id, token


def prepare_anchor(path: Path, max_side: int = 768) -> tuple[bytes, str]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"


def auto_generate_visual_prompt(hindi_text: str, act: str, timeout: int = 60) -> str:
    """Use Cloudflare Workers AI Llama 3.1 8B to turn a Hindi/Sanskrit line into an English scene prompt."""
    account_id, token = _cf_credentials()
    llm_model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.1-8b-instruct")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{llm_model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    sys_msg = (
        "You are an art director for an Indian devotional storytelling YouTube channel. "
        "Convert the given Hindi/Sanskrit narration line into ONE concise English visual scene description "
        "(20-35 words) suitable for an illustration model. Describe setting, action, lighting, and camera angle. "
        "Do NOT include text, captions, or quotation marks. Output ONLY the visual description."
    )
    payload = {
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Act: {act}\nLine: {hindi_text}"},
        ],
        "max_tokens": 90,
        "temperature": 0.4,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if not r.ok:
        return f"Serene Indian devotional storybook scene depicting: {hindi_text}"
    data = r.json()
    text = str(data.get("result", {}).get("response", "")).strip()
    return text.replace("\n", " ").strip('" ') or f"Serene Indian devotional storybook scene depicting: {hindi_text}"


def deterministic_seed(job_id: str) -> int:
    return int(hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:8], 16) % 2147483647


def generate_scene_image(
    prompt: str,
    negative_prompt: str = "",
    flux_safety_suffix: str = "",
    seed: int = 42,
    anchor_path: Path | None = None,
    timeout: int = 180,
) -> bytes:
    account_id, token = _cf_credentials()
    model = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
    model_low = model.lower()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}"}

    is_flux = "flux" in model_low
    is_klein = "klein" in model_low

    for attempt, backoff in enumerate((2, 4, 8), start=1):
        if is_flux:
            full_prompt = f"{prompt}, {flux_safety_suffix}".strip(", ") if flux_safety_suffix else prompt
            if is_klein:
                # FLUX.2 Klein 4B uses multipart form-data (4 steps, ~104 Neurons/image)
                files: dict[str, Any] = {
                    "prompt": (None, full_prompt),
                    "width": (None, "1024"),
                    "height": (None, "576"),
                    "steps": (None, "4"),
                }
                if anchor_path and anchor_path.is_file():
                    img_bytes, mime = prepare_anchor(anchor_path)
                    files["image"] = ("anchor.png", img_bytes, mime)
                r = requests.post(url, headers=headers, files=files, timeout=timeout)
            else:
                # FLUX.1 Schnell uses JSON (no negative_prompt or seed)
                r = requests.post(url, headers=headers, json={"prompt": full_prompt, "steps": 6}, timeout=timeout)
        else:
            # Phoenix 1.0 / SDXL: full negative_prompt + deterministic seed support
            payload = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": 1024,
                "height": 576,
                "steps": 25,
                "guidance": 4.5,
                "seed": seed,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            print(f"   Cloudflare HTTP {r.status_code}; retrying in {backoff}s (attempt {attempt}/3)...", flush=True)
            time.sleep(backoff)
            continue
        if not r.ok:
            raise RuntimeError(f"Cloudflare HTTP {r.status_code}: {r.text[:800]}")
        break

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


HUMAN_KEYWORDS = (
    "king", "queen", "prince", "boy", "girl", "woman", "man",
    "sage", "rishi", "priest", "devotee", "hand", "hands", "fingers", "holding",
)


def audit_frame_with_vision(raw_png_bytes: bytes, scene_desc: str, timeout: int = 60) -> tuple[bool, str]:
    """Stage 1B: Use Cloudflare Llama 3.2 11B Vision to catch beard-bleed, extra hands, or wrong subjects."""
    account_id, token = _cf_credentials()
    model = os.getenv("CLOUDFLARE_VISION_MODEL", "@cf/meta/llama-3.2-11b-vision-instruct")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    b64_img = base64.b64encode(raw_png_bytes).decode("ascii")
    prompt = (
        f"Expected scene: {scene_desc}\n"
        "Inspect this illustration strictly for major defects:\n"
        "1. Bearded woman or bearded young child.\n"
        "2. Severely deformed/extra hands, extra heads, or fused bodies.\n"
        "3. Completely wrong subject gender/count (e.g., two women when a single king was requested).\n"
        "Reply ONLY with valid JSON: {\"pass\": true/false, \"reason\": \"short reason\"}"
    )
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        ],
        "max_tokens": 120,
        "temperature": 0.0,
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if not r.ok:
            return True, f"vision_http_{r.status_code}"
        raw = str(r.json().get("result", {}).get("response", "")).strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(raw[start : end + 1])
            return bool(data.get("pass", True)), str(data.get("reason", ""))
    except Exception as exc:
        return True, f"vision_skipped:{exc}"
    return True, "ok"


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


def prepare_preanimated_clip(src_mp4: Path, out_mp4: Path, duration_sec: float) -> None:
    """Normalize a pre-animated clip (e.g. LivePortrait/MuseTalk/Wan) to 1080p 30fps and exact duration."""
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-stream_loop", "-1", "-i", str(src_mp4),
        "-t", f"{duration_sec:.3f}",
        "-vf", f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
               f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1,format=yuv420p",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def render_animated_scene(
    img_path: Path,
    out_mp4: Path,
    duration_sec: float,
    motion_idx: int,
) -> None:
    """Render one jitter-free 1080p 30fps Ken Burns clip using 8K supersampling before zoompan."""
    frames = max(1, int(round(duration_sec * FPS)))
    mode = motion_idx % 4
    if mode == 0:
        zp = f"zoompan=z='min(zoom+0.00040,1.10)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif mode == 1:
        zp = f"zoompan=z='if(eq(on,1),1.10,max(zoom-0.00040,1.0))':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif mode == 2:
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"
    else:
        zp = f"zoompan=z='1.08':d={frames}:x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':s={WIDTH}x{HEIGHT}:fps={FPS}"

    vf = (
        f"scale=7680:4320:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=7680:4320,{zp},setsar=1,format=yuv420p"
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
    parser.add_argument("--prompts", type=Path, default=None, help="Optional path to visual_prompts.json")
    parser.add_argument("--clips-dir", type=Path, default=None, help="Optional folder with pre-animated <tag>.mp4 clips")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--anchor", type=Path, default=None, help="Optional style anchor PNG")
    parser.add_argument("--drone", type=Path, default=None, help="Optional looping tanpura drone audio")
    parser.add_argument("--broll-dir", type=Path, default=Path("assets/broll_bank"), help="Cached devotional B-roll PNG folder")
    parser.add_argument("--overlay", type=Path, default=Path("assets/golden_embers.mp4"), help="Optional looping black-bg particle overlay")
    parser.add_argument("--skip-vision-audit", action="store_true", help="Skip Stage 1B Vision Critic on human frames")
    parser.add_argument("--overwrite-images", action="store_true", help="Regenerate existing scene images")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    voice_wav = (args.manifest.parent / manifest["audio"]["file"]).resolve()
    if not voice_wav.is_file():
        sys.exit(f"Missing dry vocal file: {voice_wav}")

    if args.prompts and args.prompts.is_file():
        prompts_cfg = json.loads(args.prompts.read_text(encoding="utf-8"))
    else:
        prompts_cfg = {}

    style_prefix = str(prompts_cfg.get("style_prefix", DEFAULT_STYLE_PREFIX)).strip()
    negative = str(prompts_cfg.get("negative_prompt", DEFAULT_NEGATIVE)).strip()
    flux_safety_suffix = str(prompts_cfg.get("flux_safety_suffix", "")).strip()
    job_seed = deterministic_seed(manifest["job_id"])
    prompt_map: dict[str, str] = dict(prompts_cfg.get("scenes", {}))
    broll_map: dict[str, str] = dict(prompts_cfg.get("broll_scenes", {}))

    scenes = manifest.get("scenes", [])
    if not scenes:
        sys.exit("voice_manifest.json contains no scenes.")

    total_dur = float(manifest["audio"]["duration_sec"])
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve per-scene visual source: pre-animated clip OR FLUX.2 Klein 4B image
    scene_sources: list[tuple[str, Path]] = []
    auto_generated_prompts: dict[str, str] = {}

    for idx, sc in enumerate(scenes, 1):
        tag = sc["tag"]
        pre_clip = (args.clips_dir / f"{tag}.mp4") if args.clips_dir else None
        if pre_clip and pre_clip.is_file():
            print(f"[{idx}/{len(scenes)}] Using pre-animated clip: {pre_clip.name}", flush=True)
            scene_sources.append(("video", pre_clip.resolve()))
            continue

        # 1a. Reuse cached B-roll PNG if tagged and present (0 Neurons)
        broll_key = broll_map.get(tag)
        if broll_key and args.broll_dir and args.broll_dir.is_dir():
            broll_png = args.broll_dir / f"{broll_key}.png"
            if broll_png.is_file():
                print(f"[{idx}/{len(scenes)}] Reusing cached B-roll: {broll_png.name} (0 Neurons)", flush=True)
                scene_sources.append(("image", broll_png.resolve()))
                continue

        img_dest = frames_dir / f"{idx:02d}_{tag}.png"
        if img_dest.exists() and not args.overwrite_images:
            print(f"[{idx}/{len(scenes)}] Reuse frame: {img_dest.name}", flush=True)
            scene_sources.append(("image", img_dest))
            continue

        scene_desc = prompt_map.get(tag)
        if not scene_desc:
            print(f"[{idx}/{len(scenes)}] Auto-writing visual prompt for [{tag}] via Llama 3.1...", flush=True)
            scene_desc = auto_generate_visual_prompt(sc["text"], sc.get("act", "narration"))
            auto_generated_prompts[tag] = scene_desc
            print(f"   Prompt -> {scene_desc}", flush=True)

        full_prompt = f"{scene_desc}. {style_prefix}".strip()
        has_human = any(k in scene_desc.lower() for k in HUMAN_KEYWORDS)
        max_tries = 3 if (has_human and not args.skip_vision_audit) else 1

        raw = b""
        for gen_try in range(1, max_tries + 1):
            print(f"[{idx}/{len(scenes)}] Generating frame for [{tag}] (try {gen_try}/{max_tries})...", flush=True)
            raw = generate_scene_image(
                full_prompt,
                negative_prompt=negative,
                flux_safety_suffix=flux_safety_suffix,
                seed=job_seed + idx + (gen_try - 1) * 101,
                anchor_path=args.anchor,
            )
            if not has_human or args.skip_vision_audit or gen_try == max_tries:
                break
            passed, reason = audit_frame_with_vision(raw, scene_desc)
            if passed:
                print(f"   Vision Audit PASS ({reason})", flush=True)
                break
            print(f"   Vision Audit REJECTED ({reason}) -> regenerating...", flush=True)
            full_prompt = f"{scene_desc}, strictly accurate anatomy and gender. {style_prefix}".strip()
            time.sleep(1.5)

        dims = save_clean_png(raw, img_dest)
        print(f"   OK -> {img_dest.name} ({dims})", flush=True)
        scene_sources.append(("image", img_dest))
        if idx < len(scenes):
            time.sleep(2.0)

    if auto_generated_prompts:
        (out_dir / "auto_prompts.json").write_text(
            json.dumps({"style_prefix": style_prefix, "scenes": auto_generated_prompts}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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

        # 3. Render or normalize each scene clip to 1080p 30fps
        clip_paths: list[Path] = []
        for i, ((kind, src_path), nom_dur) in enumerate(zip(scene_sources, nom_durs)):
            clip_dur = nom_dur + (fade_sec if i < len(scenes) - 1 else 0.0)
            clip_mp4 = work / f"clip_{i:02d}.mp4"
            if kind == "video":
                print(f"[{i + 1}/{len(scenes)}] Normalizing pre-animated clip {src_path.name} ({clip_dur:.2f}s)...", flush=True)
                prepare_preanimated_clip(src_path, clip_mp4, clip_dur)
            else:
                print(f"[{i + 1}/{len(scenes)}] Smooth-animating {src_path.name} ({clip_dur:.2f}s)...", flush=True)
                render_animated_scene(src_path, clip_mp4, clip_dur, motion_idx=i)
            clip_paths.append(clip_mp4)

        # 4. Write Devanagari ASS subtitles & finish broadcast audio
        ass_path = work / "captions.ass"
        write_ass_subtitles(scenes, ass_path)

        master_audio = work / "master_audio.m4a"
        print("Mastering audio (sanctum reverb + -14.0 LUFS)...", flush=True)
        build_final_audio(voice_wav, master_audio, total_dur, manifest, args.drone)

        # 5. Stitch xfade timeline + burn Devanagari subtitles + mux audio
        final_mp4 = (out_dir / f"{manifest['job_id']}_1080p.mp4").resolve()
        inputs: list[str] = []
        for cp in clip_paths:
            inputs.extend(["-i", str(cp)])
        audio_idx = len(clip_paths)
        inputs.extend(["-i", str(master_audio)])

        overlay_idx = None
        if args.overlay and args.overlay.is_file():
            overlay_idx = len(clip_paths) + 1
            inputs.extend(["-stream_loop", "-1", "-i", str(args.overlay)])

        filter_parts: list[str] = []
        prev = "0:v"
        for i in range(1, len(clip_paths)):
            nxt = f"xf{i}"
            filter_parts.append(
                f"[{prev}][{i}:v]xfade=transition=fade:duration={fade_sec:.3f}:offset={cuts[i]:.3f}[{nxt}]"
            )
            prev = nxt

        if overlay_idx is not None:
            filter_parts.append(
                f"[{overlay_idx}:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH}:{HEIGHT},fps={FPS},format=yuv420p[ovl]"
            )
            filter_parts.append(
                f"[{prev}][ovl]blend=all_mode=screen:all_opacity=0.35:shortest=1,"
                f"vignette=PI/5,ass=captions.ass,format=yuv420p[outv]"
            )
        else:
            filter_parts.append(f"[{prev}]vignette=PI/5,ass=captions.ass,format=yuv420p[outv]")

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
