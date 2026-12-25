#!/usr/bin/env python3
"""Clean CPU audition script for ai4bharat/indic-parler-tts (Divya/Rohit/Rani)."""
import argparse
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

SAMPLE_RATE = 44100
REPO = "ai4bharat/indic-parler-tts"

DEFAULT_SCENES = [
    ("intro", "शुभ प्रभात। आज शुक्रवार है — चलिए एक नज़र डालते हैं आज के पंचांग और शुभ मुहूर्त पर।"),
    ("panchang", "आज मार्गशीर्ष कृष्ण पक्ष की तृतीया तिथि है। चंद्रमा आर्द्रा नक्षत्र में रहेंगे, और दिन को खास बना रहा है शुभ योग।"),
    ("muhurat", "कोई ज़रूरी काम शुरू करना हो, तो सबसे अच्छा समय रहेगा अभिजित मुहूर्त, सुबह 11 बजकर 52 मिनट से दोपहर 12 बजकर 36 मिनट तक। लेकिन ध्यान रखिए, सुबह 10 बजकर 52 मिनट से दोपहर 12 बजकर 14 मिनट तक राहुकाल रहेगा, इस दौरान नई शुरुआत न करें।"),
    ("guidance", "आज यात्रा के लिए पश्चिम दिशा में दिशा शूल है — ज़रूरी हो तो मीठा दही खाकर निकलें। शुभ रंग सफेद और हल्का गुलाबी रहेगा, और आज माँ लक्ष्मी जी का स्मरण दिन को सकारात्मक ऊर्जा देगा।"),
    ("outro", "ईश्वर करे आपका आज का दिन शुभ और सफल हो। रोज़ सुबह ऐसे ही सटीक पंचांग के लिए वीडियो को लाइक, शेयर और चैनल को सब्सक्राइब ज़रूर करें — और अपने शहर का पूरा मुहूर्त देखने के लिए, आज ही डाउनलोड करें सिद्धांता ऐप।"),
]


def decode_pcm(path: Path, sr: int = SAMPLE_RATE, af: str | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    return np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()


def trim_silence_safe(pcm: np.ndarray, sr: int = SAMPLE_RATE, thresh: float = 0.0012) -> np.ndarray:
    active = np.flatnonzero(np.abs(pcm) > thresh)
    if active.size == 0:
        return pcm
    lead = int(0.06 * sr)
    tail = int(0.18 * sr)
    return pcm[max(0, int(active[0]) - lead) : min(len(pcm), int(active[-1]) + tail)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", default="Divya", choices=["Divya", "Rohit", "Rani", "Aman"])
    parser.add_argument(
        "--description",
        default="{speaker} speaks in a warm, expressive, and engaging tone with natural pitch variation at a moderate conversational pace. The recording is very clear audio with no background noise and close-sounding studio quality.",
    )
    parser.add_argument("--tanpura", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("audition_divya.mp3"))
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is missing.")

    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Loading {REPO} on CPU ({torch.get_num_threads()} threads)...")
    model = ParlerTTSForConditionalGeneration.from_pretrained(REPO, token=token)
    prompt_tok = AutoTokenizer.from_pretrained(REPO, token=token)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path, token=token)

    desc_text = args.description.format(speaker=args.speaker)
    desc_in = desc_tok(desc_text, return_tensors="pt")

    lead_in, scene_gap, outro_tail = 0.45, 0.65, 1.45
    parts = [np.zeros(round(lead_in * SAMPLE_RATE), dtype=np.float32)]
    intervals, cursor = [], lead_in

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for i, (tag, text) in enumerate(DEFAULT_SCENES):
            print(f"Synthesizing [{tag}] with {args.speaker}...")
            p_in = prompt_tok(text, return_tensors="pt")
            with torch.no_grad():
                gen = model.generate(
                    input_ids=desc_in.input_ids,
                    attention_mask=desc_in.attention_mask,
                    prompt_input_ids=p_in.input_ids,
                    prompt_attention_mask=p_in.attention_mask,
                    do_sample=True,
                    temperature=0.85,
                )
            wav_path = work / f"{i}_{tag}.wav"
            sf.write(str(wav_path), gen.cpu().numpy().squeeze(), model.config.sampling_rate)
            pcm = trim_silence_safe(decode_pcm(wav_path))
            dur = len(pcm) / SAMPLE_RATE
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
            "highpass=f=85,equalizer=f=380:t=q:w=1.2:g=-2.2,lowshelf=g=1.6:f=150:w=0.7,"
            "equalizer=f=3400:t=q:w=1.4:g=1.2,equalizer=f=6600:t=q:w=2.0:g=-2.5,"
            "acompressor=threshold=-19dB:ratio=1.9:attack=22:release=240:makeup=1.5,"
            "alimiter=limit=0.95"
        )
        subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(raw_wav), "-af", af, str(pol_wav)], check=True)
        voice_bus = decode_pcm(pol_wav)
        n = len(voice_bus)

        if args.tanpura and args.tanpura.exists():
            bed = decode_pcm(args.tanpura, SAMPLE_RATE, af="lowpass=f=3600")
            bed = np.tile(bed, (n + len(bed) - 1) // len(bed))[:n]
            mask = np.zeros(n, dtype=np.float32)
            for s0, s1 in intervals:
                mask[round(s0 * SAMPLE_RATE) : min(n, round(s1 * SAMPLE_RATE))] = 1.0
            win = int(0.80 * SAMPLE_RATE)
            ker = np.hanning(win).astype(np.float32)
            ker /= ker.sum()
            env = np.convolve(mask, ker, mode="same")
            mixed = bed * (0.20 - 0.115 * np.clip(env, 0, 1)) + voice_bus * 0.94
        else:
            mixed = voice_bus * 0.94

        fi, fo = min(n, round(0.5 * SAMPLE_RATE)), min(n, round(1.2 * SAMPLE_RATE))
        mixed[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        mixed[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        peak = float(np.max(np.abs(mixed))) or 1.0
        if peak > 0.95:
            mixed = np.tanh(mixed / peak * 1.08) * 0.95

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
    print(f"Saved: {args.out} ({n / SAMPLE_RATE:.1f}s)")


if __name__ == "__main__":
    main()
