"""Measure dry vocal physics and write the standardized voice_manifest.json."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def measure_integrated_lufs(wav_path: Path) -> float:
    """Measure EBU R128 integrated loudness using FFmpeg's ebur128 filter."""
    command = [
        "ffmpeg", "-nostdin", "-i", str(wav_path),
        "-af", "ebur128=framelog=quiet",
        "-f", "null", "-",
    ]
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg LUFS measurement failed for {wav_path}: {process.stderr.strip()}")

    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", process.stderr or "")
    if not matches:
        raise RuntimeError(f"FFmpeg did not report integrated LUFS for {wav_path}.")
    return round(float(matches[-1]), 2)


def measure_voice_physics(
    wav_path: Path,
    scenes: list[dict[str, Any]],
    recommended_reverb: dict[str, Any],
) -> tuple[dict[str, Any], float, int, int]:
    """Compute audio metadata and voice_physics from a rendered vocal WAV."""
    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.size == 0:
        raise ValueError(f"Cannot build a manifest for empty audio: {wav_path}")

    if audio.ndim == 2:
        channels = int(audio.shape[1])
        mono = np.mean(audio, axis=1)
    else:
        channels = 1
        mono = audio

    duration_sec = round(len(mono) / float(sample_rate), 3)
    active = mono[np.abs(mono) > 0.001]
    rms_value = (
        float(np.sqrt(np.mean(active ** 2)))
        if active.size
        else float(np.sqrt(np.mean(mono ** 2)))
    )
    rms_dbfs = round(20.0 * np.log10(max(rms_value, 1e-9)), 2)
    integrated_lufs = measure_integrated_lufs(wav_path)

    dominant_band = [200, 3400]
    if mono.size >= 2048:
        segment = mono[: min(mono.size, sample_rate * 60)]
        spectrum = np.abs(np.fft.rfft(segment)) ** 2
        frequencies = np.fft.rfftfreq(segment.size, d=1.0 / sample_rate)
        mask = (frequencies >= 60.0) & (frequencies <= 8000.0)
        band_frequencies = frequencies[mask]
        band_power = spectrum[mask]
        total_power = float(np.sum(band_power))
        if total_power > 0.0:
            cumulative_power = np.cumsum(band_power) / total_power
            low_index = min(int(np.searchsorted(cumulative_power, 0.10)), len(band_frequencies) - 1)
            high_index = min(int(np.searchsorted(cumulative_power, 0.90)), len(band_frequencies) - 1)
            low_hz = int(round(float(band_frequencies[low_index])))
            high_hz = int(round(float(band_frequencies[high_index])))
            dominant_band = [max(60, low_hz), min(8000, max(low_hz + 200, high_hz))]

    speech_time = sum(float(scene.get("duration", 0.0)) for scene in scenes)
    duty_cycle = round(min(1.0, max(0.0, speech_time / duration_sec)), 3) if duration_sec else 0.0
    voice_physics = {
        "integrated_lufs": integrated_lufs,
        "rms_dbfs": rms_dbfs,
        "dominant_band_hz": dominant_band,
        "speech_duty_cycle": duty_cycle,
        "recommended_reverb": recommended_reverb,
    }
    return voice_physics, duration_sec, int(sample_rate), channels


def write_voice_manifest(
    out_dir: Path,
    wav_filename: str,
    job_id: str,
    script_hash: str,
    profile: dict[str, Any],
    brand_hint: str,
    scenes: list[dict[str, Any]],
) -> Path:
    """Assemble and write voice_manifest.json alongside the produced WAV."""
    wav_path = out_dir / wav_filename
    voice_physics, duration_sec, sample_rate, channels = measure_voice_physics(
        wav_path=wav_path,
        scenes=scenes,
        recommended_reverb=profile["recommended_reverb"],
    )

    manifest = {
        "schema_version": 1,
        "producer": "indic_audio_studio",
        "job_id": job_id,
        "script_hash": script_hash,
        "content_type": profile.get("content_type", profile["name"]),
        "brand_hint": brand_hint,
        "audio": {
            "file": wav_filename,
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_sec": duration_sec,
            "pre_polished": True,
        },
        "voice_physics": voice_physics,
        "music_brief": profile["music_brief"],
        "scenes": scenes,
    }
    manifest_path = out_dir / "voice_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path
