#!/usr/bin/env python3
"""Lofi Rig Studio — 60-Minute Mix Assembler (Module D).

Assembles 1–3 seamless 16s/20s loop MP4s with a mastered audio track (WAV/MP3/M4A):
  - 1 loop:  near-instant FFmpeg -stream_loop -1 -c:v copy (zero video re-encoding)
  - 2-3 loops: extends each loop to its segment duration, joins with 4s xfade
               cross-dissolves, and muxes audio (-c:a aac -b:a 192k -shortest).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def probe_duration_sec(media_path: Path) -> float:
    """Return media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dur = float(res.stdout.strip())
    if dur <= 0.0:
        raise ValueError(f"Invalid media duration ({dur}s) for {media_path}")
    return dur


def assemble_mix(
    loops: list[Path],
    audio_path: Path,
    out_mp4: Path,
    xfade_sec: float = 4.0,
    duration_sec: float | None = None,
    preset: str = "veryfast",
    crf: int = 18,
    normalize_lufs: bool = False,
) -> None:
    if not loops:
        raise ValueError("At least one loop MP4 is required.")
    for p in loops:
        if not p.is_file():
            raise FileNotFoundError(f"Loop MP4 not found: {p}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    total_sec = duration_sec if duration_sec is not None else probe_duration_sec(audio_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    audio_filters: list[str] = []
    if normalize_lufs:
        audio_filters = ["-af", "loudnorm=I=-14.0:TP=-1.0:LRA=11"]

    # ── Fast Path: Single Loop (near-instant stream copy, zero video re-encode) ──
    if len(loops) == 1:
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-v", "error",
            "-stream_loop", "-1", "-i", str(loops[0]),
            "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            *audio_filters,
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{total_sec:.3f}",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        print(f"[Assemble] Single-loop stream-copy ({total_sec:.1f}s) -> {out_mp4.name}", flush=True)
        subprocess.run(cmd, check=True)
        print(f"[DONE] Built {out_mp4} in {time.time() - t0:.1f}s", flush=True)
        return

    # ── Multi-Loop Path (2–3 phases with xfade cross-dissolves) ──
    n = len(loops)
    # Clamp xfade if testing with a very short audio clip
    xf = min(xfade_sec, max(0.5, (total_sec / n) * 0.35))
    # Each segment needs extra overlap so total post-xfade duration == total_sec
    seg_dur = (total_sec + xf * (n - 1)) / n

    cmd = ["ffmpeg", "-y", "-nostdin", "-v", "error"]
    for lp in loops:
        cmd += ["-stream_loop", "-1", "-t", f"{seg_dur:.3f}", "-i", str(lp)]
    cmd += ["-i", str(audio_path)]

    # Build chained xfade filter_complex
    filter_parts: list[str] = []
    for i in range(n):
        filter_parts.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")

    prev_label = "v0"
    for i in range(1, n):
        offset = i * (seg_dur - xf)
        out_label = f"xf{i}"
        filter_parts.append(
            f"[{prev_label}][v{i}]xfade=transition=fade:duration={xf:.3f}:offset={offset:.3f}[{out_label}]"
        )
        prev_label = out_label

    filter_parts.append(f"[{prev_label}]format=yuv420p[outv]")
    filter_complex = ";".join(filter_parts)

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-map", f"{n}:a:0",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        *audio_filters,
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{total_sec:.3f}",
        "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    print(
        f"[Assemble] {n}-phase xfade ({total_sec:.1f}s total, {seg_dur:.1f}s/segment, {xf:.1f}s crossfade) -> {out_mp4.name}",
        flush=True,
    )
    subprocess.run(cmd, check=True)
    print(f"[DONE] Built {out_mp4} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lofi Rig Studio — Stream-Loop + Xfade Mix Assembler")
    parser.add_argument(
        "--loops",
        type=Path,
        nargs="+",
        required=True,
        help="1 to 3 seamless loop MP4s in chronological order (e.g. dusk.mp4 twilight.mp4 midnight.mp4)",
    )
    parser.add_argument("--audio", type=Path, required=True, help="Mastered audio track (WAV/MP3/M4A)")
    parser.add_argument("--out", type=Path, required=True, help="Final output MP4 path")
    parser.add_argument("--xfade-sec", type=float, default=4.0, help="Crossfade duration between phases (default: 4.0s)")
    parser.add_argument("--duration-sec", type=float, default=None, help="Optional duration override in seconds")
    parser.add_argument("--preset", type=str, default="veryfast", help="x264 preset for multi-loop xfade encoding")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF quality (default: 18)")
    parser.add_argument("--normalize-lufs", action="store_true", help="Apply -14.0 LUFS loudnorm if audio is unmastered")
    args = parser.parse_args()

    try:
        assemble_mix(
            loops=args.loops,
            audio_path=args.audio,
            out_mp4=args.out,
            xfade_sec=args.xfade_sec,
            duration_sec=args.duration_sec,
            preset=args.preset,
            crf=args.crf,
            normalize_lufs=args.normalize_lufs,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
