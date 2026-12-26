#!/usr/bin/env python3
"""Production CPU IndicF5 voice worker: generates dry voice.mp3 + timings.json."""
import argparse
import base64
import hashlib
import inspect
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
import torch
from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
from huggingface_hub import login
from transformers import AutoModel

SAMPLE_RATE = 44100
INDICF5_SR = 24000
REPO = "ai4bharat/IndicF5"

HINDI_NUMS = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस",
    "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस",
    "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस",
    "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस",
    "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास",
    "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
]

ACT_PROFILES = {
    "intro": {"speed_mult": 1.00, "cfg_strength": 2.2, "post_gap": 0.28},
    "content": {"speed_mult": 1.00, "cfg_strength": 2.0, "post_gap": 0.36},
    "outro": {"speed_mult": 1.00, "cfg_strength": 2.2, "post_gap": 0.90},
}


def normalize_hindi_text(text: str) -> str:
    def _num_to_hi(match: re.Match) -> str:
        n = int(match.group(0))
        return HINDI_NUMS[n] if 0 <= n < len(HINDI_NUMS) else match.group(0)

    cleaned = text.replace("—", ",").replace("–", " से ").replace("सिद्धांत ", "सिद्धांता ")
    cleaned = re.sub(r"\b\d{1,2}\b", _num_to_hi, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def decode_pcm(path: Path, sr: int = SAMPLE_RATE, af: str | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    return np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()


def trim_and_soften(pcm: np.ndarray, sr: int = SAMPLE_RATE, thresh: float = 0.0015) -> np.ndarray:
    active = np.flatnonzero(np.abs(pcm) > thresh)
    if active.size > 0:
        lead = int(0.045 * sr)
        tail = int(0.18 * sr)
        pcm = pcm[max(0, int(active[0]) - lead) : min(len(pcm), int(active[-1]) + tail)]
    fade = min(len(pcm) // 4, int(0.020 * sr))
    if fade > 1:
        pcm = pcm.copy()
        pcm[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pcm[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return pcm


def load_scenes(scenes_json: Path | None, scenes_b64: str | None) -> tuple[list[dict], str]:
    if scenes_b64:
        raw = base64.b64decode(scenes_b64.strip()).decode("utf-8")
    elif scenes_json and scenes_json.exists():
        raw = scenes_json.read_text(encoding="utf-8")
    else:
        raise SystemExit("Provide either --scenes-b64 or --scenes-json.")

    data = json.loads(raw)
    if not isinstance(data, list) or not data:
        raise SystemExit("Scenes payload must be a non-empty JSON list.")

    normalized = []
    for idx, item in enumerate(data):
        tag = str(item.get("tag") or f"scene_{idx + 1}")
        act = str(item.get("act") or ("intro" if tag == "intro" else "outro" if tag == "outro" else "content"))
        if act not in ACT_PROFILES:
            act = "content"
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        normalized.append({"tag": tag, "act": act, "text": text})

    canonical = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    script_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return normalized, script_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--scenes-json", type=Path, default=None)
    parser.add_argument("--scenes-b64", type=str, default=None)
    parser.add_argument("--ref-audio", type=Path, default=Path("assets/ref_voice.wav"))
    parser.add_argument("--ref-text", type=Path, default=Path("assets/ref_text.txt"))
    parser.add_argument("--tempo", type=float, default=1.00)
    parser.add_argument("--nfe-step", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    has_local_cache = (hf_home / "hub" / "models--ai4bharat--IndicF5" / "snapshots").exists()
    if not token and not has_local_cache:
        raise SystemExit("HF_TOKEN environment variable is missing (and no local .hf_cache found).")
    if not args.ref_audio.exists() or not args.ref_text.exists():
        raise SystemExit(f"Missing reference files: {args.ref_audio} / {args.ref_text}")

    scenes, script_hash = load_scenes(args.scenes_json, args.scenes_b64)
    ref_text = args.ref_text.read_text(encoding="utf-8").strip()

    if token:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        login(token=token, add_to_git_credential=False)
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    torch.set_num_threads(os.cpu_count() or 4)
    t_load = time.perf_counter()
    print(f"Loading {REPO} on CPU ({torch.get_num_threads()} threads, nfe_step={args.nfe_step})...", flush=True)
    load_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": False}
    if token:
        load_kwargs["token"] = token
    else:
        load_kwargs["local_files_only"] = True
    model = AutoModel.from_pretrained(REPO, **load_kwargs)
    print(f"Model ready in {time.perf_counter() - t_load:.1f}s", flush=True)

    lead_in = 0.25
    parts = [np.zeros(round(lead_in * SAMPLE_RATE), dtype=np.float32)]
    timings = []
    cursor = lead_in

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        norm_ref = work / "ref_24k_mono.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", str(args.ref_audio), "-t", "12", "-ar", str(INDICF5_SR), "-ac", "1",
                "-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5",
                str(norm_ref),
            ],
            check=True,
        )

        use_direct = hasattr(model, "ema_model") and hasattr(model, "vocoder")
        if use_direct:
            prep_params = inspect.signature(preprocess_ref_audio_text).parameters
            prep_kwargs = {"device": "cpu"} if "device" in prep_params else {}
            proc_ref_audio, proc_ref_text = preprocess_ref_audio_text(str(norm_ref), ref_text, **prep_kwargs)
            ema_model = getattr(model.ema_model, "_orig_mod", model.ema_model)
            vocoder = getattr(model.vocoder, "_orig_mod", model.vocoder)
            infer_params = inspect.signature(infer_process).parameters
            supports_speed = "speed" in infer_params
        else:
            infer_params = {}
            supports_speed = False

        for i, scene in enumerate(scenes):
            tag, act = scene["tag"], scene["act"]
            prof = ACT_PROFILES[act]
            eff_speed = round(max(0.90, min(1.12, args.tempo * prof["speed_mult"])), 3)
            spoken_text = normalize_hindi_text(scene["text"])

            t0 = time.perf_counter()
            print(f"[{i + 1}/{len(scenes)} {tag}/{act}] speed={eff_speed} ({len(spoken_text)} chars)", flush=True)

            with torch.no_grad():
                if use_direct:
                    extra = {}
                    if "mel_spec_type" in infer_params:
                        extra["mel_spec_type"] = "vocos"
                    if "nfe_step" in infer_params:
                        extra["nfe_step"] = args.nfe_step
                    if "cfg_strength" in infer_params:
                        extra["cfg_strength"] = prof["cfg_strength"]
                    if supports_speed:
                        extra["speed"] = eff_speed
                    if "device" in infer_params:
                        extra["device"] = "cpu"
                    audio, out_sr, _ = infer_process(proc_ref_audio, proc_ref_text, spoken_text, ema_model, vocoder, **extra)
                else:
                    audio = model(spoken_text, ref_audio_path=str(norm_ref), ref_text=ref_text)
                    out_sr = INDICF5_SR

            audio_np = np.asarray(audio).squeeze()
            audio_np = audio_np.astype(np.float32) / 32768.0 if audio_np.dtype == np.int16 else audio_np.astype(np.float32)
            raw_dur = len(audio_np) / out_sr
            rms = float(np.sqrt(np.mean(audio_np ** 2))) if audio_np.size else 0.0
            print(f"   raw={raw_dur:.2f}s rms={rms:.4f} (took {time.perf_counter() - t0:.1f}s)", flush=True)
            if raw_dur < 0.8 or rms < 0.004:
                raise RuntimeError(f"Scene [{tag}] synthesized abnormally short/silent audio.")

            wav_path = work / f"{i:02d}_{tag}.wav"
            sf.write(str(wav_path), audio_np, int(out_sr))

            af_tempo = f"atempo={eff_speed:.2f}" if (not supports_speed and abs(eff_speed - 1.0) > 0.005) else None
            pcm = trim_and_soften(decode_pcm(wav_path, af=af_tempo))
            dur = len(pcm) / SAMPLE_RATE

            start_t = round(cursor, 3)
            end_t = round(cursor + dur, 3)
            timings.append({
                "tag": tag,
                "act": act,
                "start": start_t,
                "end": end_t,
                "duration": round(dur, 3),
                "text": scene["text"],
            })

            parts.append(pcm)
            cursor += dur
            gap = prof["post_gap"]
            parts.append(np.zeros(round(gap * SAMPLE_RATE), dtype=np.float32))
            cursor += gap

        voice_bus = np.concatenate(parts)
        raw_wav, pol_wav = work / "raw.wav", work / "pol.wav"
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((np.clip(voice_bus, -1, 1) * 32767).astype("<i2").tobytes())

        af = (
            "highpass=f=85,"
            "equalizer=f=340:t=q:w=1.2:g=-1.6,"
            "equalizer=f=3200:t=q:w=1.4:g=1.4,"
            "acompressor=threshold=-19dB:ratio=2.0:attack=20:release=220:makeup=1.5,"
            "alimiter=limit=0.95"
        )
        subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(raw_wav), "-af", af, str(pol_wav)], check=True)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_mp3 = args.out_dir / "voice.mp3"
        out_json = args.out_dir / "timings.json"
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(pol_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
            check=True,
        )

        total_dur = round(len(decode_pcm(pol_wav)) / SAMPLE_RATE, 3)
        meta = {
            "job_id": args.job_id,
            "script_hash": script_hash,
            "engine": "ai4bharat/IndicF5",
            "nfe_step": args.nfe_step,
            "audio_mode": "dry",
            "sample_rate": SAMPLE_RATE,
            "total_duration": total_dur,
            "scenes": timings,
        }
        out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Published bundle: {out_mp3} ({total_dur:.2f}s) + {out_json}", flush=True)


if __name__ == "__main__":
    main()
