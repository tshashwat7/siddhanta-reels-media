#!/usr/bin/env python3
"""CPU audition script for ai4bharat/IndicF5 with configurable nfe_step and live logging."""
import argparse
import inspect
import os
import re
import subprocess
import tempfile
import time
import urllib.request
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

FALLBACK_REF_URL = "https://github.com/AI4Bharat/IndicF5/raw/main/prompts/PAN_F_HAPPY_00001.wav"
FALLBACK_REF_TEXT = (
    "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, "
    "ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ ਹਨ।"
)

HINDI_NUMS = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस",
    "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस",
    "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस",
    "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस",
    "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास",
    "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
]

DEFAULT_SCENES = [
    (
        "intro",
        "शुभ प्रभात दोस्तों! आज शुक्रवार है, तो आइए जानते हैं आज का खास पंचांग और शुभ मुहूर्त।",
    ),
    (
        "panchang",
        "आज मार्गशीर्ष कृष्ण पक्ष की तृतीया तिथि है। चंद्रमा आर्द्रा नक्षत्र में रहेंगे, और आज बन रहा है बेहद शुभ योग।",
    ),
    (
        "muhurat_good",
        "अगर कोई ज़रूरी काम शुरू करना हो, तो सबसे अच्छा समय है अभिजित मुहूर्त, सुबह 11 बजकर 52 मिनट से दोपहर 12 बजकर 36 मिनट तक।",
    ),
    (
        "muhurat_rahu",
        "लेकिन ध्यान रखिए, सुबह 10 बजकर 52 मिनट से दोपहर 12 बजकर 14 मिनट तक राहुकाल है। इस समय में कोई भी नई शुरुआत करने से बचें।",
    ),
    (
        "guidance",
        "आज पश्चिम दिशा में दिशा शूल है, ज़रूरी यात्रा हो तो थोड़ा मीठा दही खाकर निकलें। आज का शुभ रंग सफेद और हल्का गुलाबी है, और माँ लक्ष्मी जी का स्मरण दिन को शुभ बनाएगा।",
    ),
    (
        "outro",
        "आपका आज का दिन मंगलमय और सफल हो! रोज़ सुबह ऐसे ही सटीक पंचांग के लिए वीडियो को लाइक, शेयर और चैनल को सब्सक्राइब ज़रूर करें, और आज ही डाउनलोड करें सिद्धांता ऐप।",
    ),
]


def normalize_hindi_text(text: str) -> str:
    def _num_to_hi(match: re.Match) -> str:
        n = int(match.group(0))
        return HINDI_NUMS[n] if 0 <= n < len(HINDI_NUMS) else match.group(0)

    cleaned = text.replace("—", ",").replace("–", " से ").replace("सिद्धांत ", "सिद्धांता ")
    cleaned = re.sub(r"\b\d{1,2}\b", _num_to_hi, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def decode_pcm(path: Path, sr: int = SAMPLE_RATE, af: str | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    return np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()


def trim_and_soften(pcm: np.ndarray, sr: int = SAMPLE_RATE, thresh: float = 0.002) -> np.ndarray:
    """Trim dead silence and apply 25ms edge fades so stitched scenes never click or pop."""
    active = np.flatnonzero(np.abs(pcm) > thresh)
    if active.size > 0:
        lead = int(0.05 * sr)
        tail = int(0.14 * sr)
        pcm = pcm[max(0, int(active[0]) - lead) : min(len(pcm), int(active[-1]) + tail)]
    fade = min(len(pcm) // 4, int(0.025 * sr))
    if fade > 1:
        pcm = pcm.copy()
        pcm[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pcm[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return pcm


def prepare_reference(ref_audio: Path | None, ref_text_file: Path | None, work: Path) -> tuple[Path, str]:
    """Normalize custom reference audio to 24kHz mono WAV (up to 12s) or download AI4Bharat sample."""
    raw_ref = None
    if ref_audio and ref_audio.exists():
        raw_ref = ref_audio
    else:
        for ext in ("wav", "mp3", "m4a", "flac"):
            cand = Path(f"assets/ref_voice.{ext}")
            if cand.exists():
                raw_ref = cand
                break

    if raw_ref and ref_text_file and ref_text_file.exists():
        ref_text = ref_text_file.read_text(encoding="utf-8").strip()
        if not ref_text:
            raise SystemExit(f"{ref_text_file} is empty. Add the exact transcript of {raw_ref}.")
        norm_wav = work / "ref_24k_mono.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-i", str(raw_ref), "-t", "12", "-ar", str(INDICF5_SR), "-ac", "1",
                "-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5",
                str(norm_wav),
            ],
            check=True,
        )
        print(f"Using custom reference voice: {raw_ref}", flush=True)
        return norm_wav, ref_text

    sample_wav = work / "fallback_sample.wav"
    print("No custom assets/ref_voice.* + assets/ref_text.txt found; downloading AI4Bharat sample...", flush=True)
    urllib.request.urlretrieve(FALLBACK_REF_URL, str(sample_wav))
    return sample_wav, FALLBACK_REF_TEXT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-audio", type=Path, default=Path("assets/ref_voice.wav"))
    parser.add_argument("--ref-text", type=Path, default=Path("assets/ref_text.txt"))
    parser.add_argument("--tempo", type=float, default=1.03, help="Slight Reel pace lift (1.00 = raw)")
    parser.add_argument("--nfe-step", type=int, default=16, help="Flow-matching steps (16=fast CPU, 32=max)")
    parser.add_argument("--tanpura", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("out/audition_IndicF5.mp3"))
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is missing.")

    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    login(token=token, add_to_git_credential=False)

    torch.set_num_threads(os.cpu_count() or 4)
    t_load = time.perf_counter()
    print(f"Loading {REPO} on CPU ({torch.get_num_threads()} threads, nfe_step={args.nfe_step})...", flush=True)
    model = AutoModel.from_pretrained(
        REPO,
        trust_remote_code=True,
        token=token,
        low_cpu_mem_usage=False,
    )
    print(f"Model ready in {time.perf_counter() - t_load:.1f}s", flush=True)

    lead_in, scene_gap, outro_tail = 0.35, 0.42, 1.15
    parts = [np.zeros(round(lead_in * SAMPLE_RATE), dtype=np.float32)]
    intervals, cursor = [], lead_in

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        ref_wav, ref_text = prepare_reference(args.ref_audio, args.ref_text, work)
        print(f"Reference transcript: {ref_text}", flush=True)

        use_direct_infer = hasattr(model, "ema_model") and hasattr(model, "vocoder")
        if use_direct_infer:
            prep_params = inspect.signature(preprocess_ref_audio_text).parameters
            prep_kwargs = {"device": "cpu"} if "device" in prep_params else {}
            proc_ref_audio, proc_ref_text = preprocess_ref_audio_text(str(ref_wav), ref_text, **prep_kwargs)
            ema_model = getattr(model.ema_model, "_orig_mod", model.ema_model)
            vocoder = getattr(model.vocoder, "_orig_mod", model.vocoder)
            infer_params = inspect.signature(infer_process).parameters
            print("Direct infer_process mode enabled (custom nfe_step active).", flush=True)
        else:
            print("Fallback model() mode enabled.", flush=True)

        for i, (tag, raw_text) in enumerate(DEFAULT_SCENES):
            text = normalize_hindi_text(raw_text)
            t0 = time.perf_counter()
            print(f"[{i + 1}/{len(DEFAULT_SCENES)} {tag}] ({len(text)} chars): {text}", flush=True)

            with torch.no_grad():
                if use_direct_infer:
                    extra = {}
                    if "mel_spec_type" in infer_params:
                        extra["mel_spec_type"] = "vocos"
                    if "nfe_step" in infer_params:
                        extra["nfe_step"] = args.nfe_step
                    if "device" in infer_params:
                        extra["device"] = "cpu"
                    audio, out_sr, _ = infer_process(
                        proc_ref_audio,
                        proc_ref_text,
                        text,
                        ema_model,
                        vocoder,
                        **extra,
                    )
                else:
                    audio = model(text, ref_audio_path=str(ref_wav), ref_text=ref_text)
                    out_sr = INDICF5_SR

            audio_np = np.asarray(audio).squeeze()
            if audio_np.dtype == np.int16:
                audio_np = audio_np.astype(np.float32) / 32768.0
            else:
                audio_np = audio_np.astype(np.float32)

            raw_dur = len(audio_np) / out_sr
            rms = float(np.sqrt(np.mean(audio_np ** 2))) if audio_np.size else 0.0
            elapsed = time.perf_counter() - t0
            print(f"   raw={raw_dur:.2f}s rms={rms:.4f} (took {elapsed:.1f}s)", flush=True)
            if raw_dur < 1.0 or rms < 0.004:
                raise RuntimeError(f"Scene [{tag}] synthesized abnormally short/silent audio.")

            wav_path = work / f"{i:02d}_{tag}.wav"
            sf.write(str(wav_path), audio_np, int(out_sr))

            act_tempo = args.tempo + (0.03 if tag in ("intro", "outro") else 0.0)
            af_tempo = f"atempo={act_tempo:.2f}" if abs(act_tempo - 1.0) > 0.005 else None
            pcm = trim_and_soften(decode_pcm(wav_path, af=af_tempo))

            dur = len(pcm) / SAMPLE_RATE
            print(f"   -> final {dur:.2f}s", flush=True)
            intervals.append((cursor, cursor + dur))
            parts.append(pcm)
            cursor += dur

            gap = outro_tail if i == len(DEFAULT_SCENES) - 1 else scene_gap
            parts.append(np.zeros(round(gap * SAMPLE_RATE), dtype=np.float32))
            cursor += gap

        voice_bus = np.concatenate(parts)
        raw_wav, pol_wav, mix_wav = work / "raw.wav", work / "pol.wav", work / "mix.wav"
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((np.clip(voice_bus, -1, 1) * 32767).astype("<i2").tobytes())

        af = (
            "highpass=f=85,"
            "equalizer=f=340:t=q:w=1.2:g=-1.8,"
            "equalizer=f=3200:t=q:w=1.4:g=1.4,"
            "acompressor=threshold=-19dB:ratio=2.0:attack=20:release=220:makeup=1.5,"
            "alimiter=limit=0.95"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(raw_wav), "-af", af, str(pol_wav)],
            check=True,
        )
        voice_bus = decode_pcm(pol_wav)
        n = len(voice_bus)

        if args.tanpura and args.tanpura.exists():
            bed = decode_pcm(args.tanpura, SAMPLE_RATE, af="lowpass=f=3400")
            bed = np.tile(bed, (n + len(bed) - 1) // len(bed))[:n]
            mask = np.zeros(n, dtype=np.float32)
            for s0, s1 in intervals:
                mask[round(s0 * SAMPLE_RATE) : min(n, round(s1 * SAMPLE_RATE))] = 1.0
            win = int(0.65 * SAMPLE_RATE)
            ker = np.hanning(win).astype(np.float32)
            ker /= ker.sum()
            env = np.convolve(mask, ker, mode="same")
            mixed = bed * (0.19 - 0.11 * np.clip(env, 0, 1)) + voice_bus * 0.95
        else:
            mixed = voice_bus * 0.95

        fi, fo = min(n, round(0.35 * SAMPLE_RATE)), min(n, round(1.0 * SAMPLE_RATE))
        mixed[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        mixed[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        peak = float(np.max(np.abs(mixed))) or 1.0
        if peak > 0.95:
            mixed = np.tanh(mixed / peak * 1.06) * 0.95

        with wave.open(str(mix_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((np.clip(mixed, -1, 1) * 32767).astype("<i2").tobytes())

        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(mix_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(args.out)],
            check=True,
        )
    print(f"Saved: {args.out} ({n / SAMPLE_RATE:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
