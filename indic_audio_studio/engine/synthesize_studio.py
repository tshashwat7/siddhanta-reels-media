"""Multi-speaker, profile-driven IndicF5 CPU studio worker.

Emits out/<job_id>/voice_dry.wav (48 kHz PCM_24) and voice_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
import torch
from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
from huggingface_hub import login
from transformers import AutoModel

ENGINE_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = ENGINE_DIR.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from engine.manifest_builder import write_voice_manifest
from engine.text_normalizer import chunk_scene_lines, normalize_text

RENDER_SR = 48000
INDICF5_SR = 24000
REPO = "ai4bharat/IndicF5"


def decode_pcm(path: Path, sr: int = RENDER_SR, af: str | None = None) -> np.ndarray:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if af:
        command.extend(["-af", af])
    command.extend(["-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"])
    return np.frombuffer(subprocess.check_output(command), dtype=np.float32).copy()


def trim_and_soften(
    pcm: np.ndarray,
    sr: int = RENDER_SR,
    thresh: float = 0.0015,
    pre_roll_sec: float = 0.045,
    post_roll_sec: float = 0.200,
    fade_sec: float = 0.020,
) -> np.ndarray:
    """Trim silence while preserving soft breath tails and Devanagari endings."""
    active = np.flatnonzero(np.abs(pcm) > thresh)
    if active.size:
        lead = int(pre_roll_sec * sr)
        tail = int(post_roll_sec * sr)
        pcm = pcm[max(0, int(active[0]) - lead):min(len(pcm), int(active[-1]) + tail)]
    fade = min(len(pcm) // 4, int(fade_sec * sr))
    if fade > 1:
        pcm = pcm.copy()
        pcm[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pcm[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return pcm


def load_profile(profile_name: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", profile_name):
        raise ValueError(f"Invalid profile name: {profile_name!r}")
    profile_path = STUDIO_ROOT / "profiles" / f"{profile_name}.json"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or not isinstance(profile.get("acts"), dict) or not profile["acts"]:
        raise ValueError(f"Profile must define a non-empty 'acts' object: {profile_path}")
    default_act = profile.get("default_act")
    if default_act is not None and default_act not in profile["acts"]:
        raise ValueError(f"Profile default_act {default_act!r} is not defined in {profile_path}.")
    return profile


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else STUDIO_ROOT / path


def load_job_script(
    script_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], str]:
    if not script_path.is_file():
        raise FileNotFoundError(f"Script JSON not found: {script_path}")
    payload = json.loads(script_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Script JSON root must be an object.")

    profile_name = str(payload.get("profile") or "").strip()
    if not profile_name:
        raise ValueError("Script JSON must define 'profile'.")
    profile = load_profile(profile_name)

    speakers = payload.get("speakers")
    if not isinstance(speakers, dict) or not speakers:
        raise ValueError("Script JSON must define a non-empty 'speakers' object.")
    if any(not isinstance(key, str) or not isinstance(value, str) or not value for key, value in speakers.items()):
        raise ValueError("'speakers' must map non-empty speaker names to reference directories.")

    raw_scenes = payload.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ValueError("Script JSON must define a non-empty 'scenes' list.")
    acts = profile["acts"]
    default_act = profile.get("default_act", next(iter(acts)))
    default_speaker = next(iter(speakers))
    normalized_scenes: list[dict[str, Any]] = []

    for index, item in enumerate(raw_scenes):
        if not isinstance(item, dict):
            raise ValueError(f"Scene at index {index} must be an object.")
        base_tag = str(item.get("tag") or f"scene_{index + 1:02d}")
        act = str(item.get("act") or default_act)
        if act not in acts:
            raise ValueError(f"Scene [{base_tag}] uses unknown act {act!r} for profile {profile_name!r}.")
        speaker = str(item.get("speaker") or default_speaker)
        if speaker not in speakers:
            raise ValueError(f"Scene [{base_tag}] references unknown speaker {speaker!r}.")
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue

        lines = chunk_scene_lines(raw_text)
        for line_index, line in enumerate(lines):
            tag = base_tag if len(lines) == 1 else f"{base_tag}_{line_index + 1:02d}"
            spoken_text = normalize_text(
                line,
                profile_name=profile_name,
                dict_name=profile.get("dict_name"),
                act=act,
            )
            post_gap = item.get("post_gap")
            if post_gap is not None and float(post_gap) < 0:
                raise ValueError(f"Scene [{base_tag}] post_gap must be non-negative.")
            normalized_scenes.append({
                "tag": tag,
                "act": act,
                "speaker": speaker,
                "text": line,
                "spoken_text": spoken_text,
                "post_gap_override": post_gap,
            })

    if not normalized_scenes:
        raise ValueError("No non-empty scenes found in the script.")

    hash_payload = {
        "profile": profile_name,
        "speakers": speakers,
        "scenes": [
            {
                "tag": scene["tag"],
                "act": scene["act"],
                "speaker": scene["speaker"],
                "spoken_text": scene["spoken_text"],
            }
            for scene in normalized_scenes
        ],
    }
    canonical = json.dumps(hash_payload, ensure_ascii=False, separators=(",", ":"))
    script_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return payload, profile, normalized_scenes, script_hash


def load_indicf5_model() -> Any:
    token = os.environ.get("HF_TOKEN")
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    has_local_cache = (hf_home / "hub" / "models--ai4bharat--IndicF5" / "snapshots").is_dir()
    if not token and not has_local_cache:
        raise RuntimeError(
            f"HF_TOKEN is not set and no local IndicF5 cache was found under {hf_home}."
        )

    if token:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        login(token=token, add_to_git_credential=False)
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    torch.set_num_threads(os.cpu_count() or 4)
    started = time.perf_counter()
    mode = "HF_TOKEN" if token else "offline local cache"
    print(f"Loading {REPO} on CPU ({torch.get_num_threads()} threads, {mode})...", flush=True)

    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": False}
    if token:
        load_kwargs["token"] = token
    else:
        load_kwargs["local_files_only"] = True
    model = AutoModel.from_pretrained(REPO, **load_kwargs)
    print(f"Model ready in {time.perf_counter() - started:.1f}s", flush=True)
    return model


def prepare_speaker_cache(
    speakers_map: dict[str, str],
    used_speakers: set[str],
    work_dir: Path,
    ref_highpass_hz: int,
    use_direct: bool,
) -> dict[str, dict[str, Any]]:
    """Normalize each speaker's reference and condition it once per job."""
    cache: dict[str, dict[str, Any]] = {}
    prep_params = inspect.signature(preprocess_ref_audio_text).parameters if use_direct else {}
    prep_kwargs = {"device": "cpu"} if "device" in prep_params else {}

    for speaker_key in sorted(used_speakers):
        speaker_dir = resolve_path(speakers_map[speaker_key])
        ref_wav = speaker_dir / "ref_voice.wav"
        ref_text_path = speaker_dir / "ref_text.txt"
        if not ref_wav.is_file() or not ref_text_path.is_file():
            raise FileNotFoundError(
                f"Missing reference for {speaker_key!r}; expected {ref_wav} and {ref_text_path}."
            )
        ref_text = ref_text_path.read_text(encoding="utf-8").strip()
        if not ref_text:
            raise ValueError(f"Reference transcript is empty: {ref_text_path}")

        normalized_ref = work_dir / f"ref_{len(cache):02d}_24k.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", str(ref_wav), "-t", "12", "-ar", str(INDICF5_SR), "-ac", "1",
                "-af", f"highpass=f={ref_highpass_hz},loudnorm=I=-18:TP=-1.5",
                str(normalized_ref),
            ],
            check=True,
        )
        entry: dict[str, Any] = {"norm_ref": normalized_ref, "ref_text": ref_text}
        if use_direct:
            processed_audio, processed_text = preprocess_ref_audio_text(
                str(normalized_ref), ref_text, **prep_kwargs
            )
            entry["proc_audio"] = processed_audio
            entry["proc_text"] = processed_text
        cache[speaker_key] = entry
        print(
            f"Conditioned speaker [{speaker_key}] from {speaker_dir.name} "
            f"(HPF={ref_highpass_hz} Hz)",
            flush=True,
        )
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Indic Audio Studio — Multi-Speaker IndicF5 CPU Producer")
    parser.add_argument("--script", type=Path, required=True, help="Path to scripts_inbox/*.json")
    parser.add_argument("--job-id", type=str, default=None, help="Override job_id from script JSON")
    parser.add_argument("--tempo", type=float, default=1.00, help="Global tempo multiplier (default 1.00)")
    parser.add_argument("--nfe-step", type=int, default=None, help="Override per-act nfe_step for a draft")
    parser.add_argument("--out-root", type=Path, default=STUDIO_ROOT / "out", help="Output root directory")
    args = parser.parse_args()

    if args.tempo <= 0:
        parser.error("--tempo must be greater than zero.")
    if args.nfe_step is not None and args.nfe_step <= 0:
        parser.error("--nfe-step must be greater than zero.")

    payload, profile, scenes, script_hash = load_job_script(args.script)
    job_id = str(args.job_id or payload.get("job_id") or args.script.stem)
    if job_id in ("", ".", "..") or Path(job_id).name != job_id or "/" in job_id or "\\" in job_id:
        parser.error("--job-id must be a single safe directory name.")
    brand_hint = str(payload.get("brand_hint") or "lofi_whispers")
    out_dir = args.out_root / job_id

    model = load_indicf5_model()
    use_direct = hasattr(model, "ema_model") and hasattr(model, "vocoder")
    if use_direct:
        ema_model = getattr(model.ema_model, "_orig_mod", model.ema_model)
        vocoder = getattr(model.vocoder, "_orig_mod", model.vocoder)
        infer_params = inspect.signature(infer_process).parameters
        supports_speed = "speed" in infer_params
    else:
        ema_model = vocoder = None
        infer_params = {}
        supports_speed = False

    lead_in = float(profile.get("lead_in_sec", 0.25))
    trim_threshold = float(profile.get("trim_thresh", 0.0015))
    rms_floor = float(profile.get("rms_floor", 0.0020))
    min_scene_duration = float(profile.get("min_scene_dur_sec", 0.6))
    ref_highpass = int(profile.get("ref_highpass_hz", 80))
    parts = [np.zeros(round(lead_in * RENDER_SR), dtype=np.float32)]
    scene_timings: list[dict[str, Any]] = []
    cursor = lead_in

    with tempfile.TemporaryDirectory() as temp_dir:
        work_dir = Path(temp_dir)
        used_speakers = {scene["speaker"] for scene in scenes}
        speaker_cache = prepare_speaker_cache(
            speakers_map=payload["speakers"],
            used_speakers=used_speakers,
            work_dir=work_dir,
            ref_highpass_hz=ref_highpass,
            use_direct=use_direct,
        )

        for index, scene in enumerate(scenes):
            tag = scene["tag"]
            act = scene["act"]
            speaker = scene["speaker"]
            act_config = profile["acts"][act]
            effective_speed = round(
                max(0.80, min(1.12, args.tempo * float(act_config["speed_mult"]))), 3
            )
            effective_nfe = int(
                args.nfe_step if args.nfe_step is not None else act_config.get("nfe_step", 20)
            )
            effective_cfg = float(act_config.get("cfg_strength", 2.1))
            post_gap = float(
                scene["post_gap_override"]
                if scene["post_gap_override"] is not None
                else act_config.get("post_gap", 0.40)
            )
            spoken_text = scene["spoken_text"]
            speaker_context = speaker_cache[speaker]
            started = time.perf_counter()
            print(
                f"[{index + 1}/{len(scenes)} {tag} | {speaker}/{act}] "
                f"speed={effective_speed} nfe={effective_nfe} cfg={effective_cfg} "
                f"({len(spoken_text)} chars)",
                flush=True,
            )

            with torch.no_grad():
                if use_direct:
                    extra: dict[str, Any] = {}
                    if "mel_spec_type" in infer_params:
                        extra["mel_spec_type"] = "vocos"
                    if "nfe_step" in infer_params:
                        extra["nfe_step"] = effective_nfe
                    if "cfg_strength" in infer_params:
                        extra["cfg_strength"] = effective_cfg
                    if supports_speed:
                        extra["speed"] = effective_speed
                    if "device" in infer_params:
                        extra["device"] = "cpu"
                    audio, output_sr, _ = infer_process(
                        speaker_context["proc_audio"],
                        speaker_context["proc_text"],
                        spoken_text,
                        ema_model,
                        vocoder,
                        **extra,
                    )
                else:
                    audio = model(
                        spoken_text,
                        ref_audio_path=str(speaker_context["norm_ref"]),
                        ref_text=speaker_context["ref_text"],
                    )
                    output_sr = INDICF5_SR

            audio_array = np.asarray(audio).squeeze()
            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            else:
                audio_array = audio_array.astype(np.float32)
            raw_duration = len(audio_array) / float(output_sr)
            rms = float(np.sqrt(np.mean(audio_array ** 2))) if audio_array.size else 0.0
            print(
                f"   raw={raw_duration:.2f}s rms={rms:.4f} "
                f"(took {time.perf_counter() - started:.1f}s)",
                flush=True,
            )
            if raw_duration < min_scene_duration or rms < rms_floor:
                raise RuntimeError(
                    f"Scene [{tag}] failed quality gate: raw_dur={raw_duration:.2f}s "
                    f"(min {min_scene_duration}), rms={rms:.4f} (floor {rms_floor})."
                )

            scene_wav = work_dir / f"scene_{index:04d}.wav"
            sf.write(str(scene_wav), audio_array, int(output_sr), subtype="FLOAT")
            tempo_filter = (
                f"atempo={effective_speed:.2f}"
                if not supports_speed and abs(effective_speed - 1.0) > 0.005
                else None
            )
            pcm = trim_and_soften(
                decode_pcm(scene_wav, sr=RENDER_SR, af=tempo_filter),
                sr=RENDER_SR,
                thresh=trim_threshold,
            )
            duration = len(pcm) / float(RENDER_SR)
            start = round(cursor, 3)
            end = round(cursor + duration, 3)
            scene_timings.append({
                "tag": tag,
                "act": act,
                "speaker": speaker,
                "start": start,
                "end": end,
                "duration": round(duration, 3),
                "text": scene["text"],
            })
            parts.append(pcm)
            cursor += duration
            if post_gap > 0:
                parts.append(np.zeros(round(post_gap * RENDER_SR), dtype=np.float32))
                cursor += post_gap

        voice_bus = np.concatenate(parts)
        raw_wav = work_dir / "voice_raw_48k.wav"
        sf.write(
            str(raw_wav),
            np.clip(voice_bus, -1.0, 1.0),
            RENDER_SR,
            subtype="FLOAT",
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        dry_wav = out_dir / "voice_dry.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", str(raw_wav), "-af", profile["dry_master_af"],
                "-ar", str(RENDER_SR), "-ac", "1", "-c:a", "pcm_s24le",
                str(dry_wav),
            ],
            check=True,
        )

    manifest_path = write_voice_manifest(
        out_dir=out_dir,
        wav_filename="voice_dry.wav",
        job_id=job_id,
        script_hash=script_hash,
        profile=profile,
        brand_hint=brand_hint,
        scenes=scene_timings,
    )
    print(f"Published producer bundle: {dry_wav} + {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
