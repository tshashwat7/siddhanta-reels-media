#!/usr/bin/env python3
"""3-Act expressive CPU audition script for ai4bharat/indic-parler-tts."""
import argparse
import os
import re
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

HINDI_NUMS = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस",
    "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस",
    "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस",
    "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस", "चालीस",
    "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास",
    "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
]

# Per-act style prompts tuned to Indic Parler-TTS's trained emotion & rate descriptors
ACT_PROMPTS = {
    "intro": (
        "{speaker} speaks in a happy, very expressive and animated tone at a slightly fast pace. "
        "The recording is very clear, very close-sounding studio audio with almost no background noise."
    ),
    "content": (
        "{speaker} speaks in a friendly, slightly expressive and animated conversational tone at a moderate speed "
        "with crisp pronunciation. The recording is very clear, very close-sounding studio audio with almost no background noise."
    ),
    "outro": (
        "{speaker} speaks in an excited, cheerful, very expressive and animated tone at a slightly fast pace. "
        "The recording is very clear, very close-sounding studio audio with almost no background noise."
    ),
}

# Short, punchy sentence chunks (6-14 words each) for clean Hindi pronunciation and Reel pacing
DEFAULT_SCENES = [
    (
        "intro",
        "intro",
        [
            "शुभ प्रभात दोस्तों!",
            "आज शुक्रवार है, तो आइए जानते हैं आज का खास पंचांग और शुभ मुहूर्त।",
        ],
    ),
    (
        "panchang",
        "content",
        [
            "आज मार्गशीर्ष कृष्ण पक्ष की तृतीया तिथि है।",
            "चंद्रमा आर्द्रा नक्षत्र में रहेंगे, और आज बन रहा है बेहद शुभ योग।",
        ],
    ),
    (
        "muhurat",
        "content",
        [
            "अगर कोई ज़रूरी काम शुरू करना हो, तो सबसे अच्छा समय है अभिजित मुहूर्त।",
            "यह रहेगा सुबह 11 बजकर 52 मिनट से दोपहर 12 बजकर 36 मिनट तक।",
            "लेकिन ध्यान रखिए, सुबह 10 बजकर 52 मिनट से दोपहर 12 बजकर 14 मिनट तक राहुकाल है।",
            "इस समय में कोई भी नई शुरुआत करने से बचें।",
        ],
    ),
    (
        "guidance",
        "content",
        [
            "आज पश्चिम दिशा में दिशा शूल है, ज़रूरी यात्रा हो तो थोड़ा मीठा दही खाकर निकलें।",
            "आज का शुभ रंग सफेद और हल्का गुलाबी है, और माँ लक्ष्मी जी का स्मरण दिन को शुभ बनाएगा।",
        ],
    ),
    (
        "outro",
        "outro",
        [
            "आपका आज का दिन मंगलमय और सफल हो!",
            "रोज़ सुबह ऐसे ही सटीक पंचांग के लिए वीडियो को लाइक, शेयर और चैनल को सब्सक्राइब ज़रूर करें।",
            "और अपने शहर का पूरा मुहूर्त देखने के लिए, आज ही डाउनलोड करें सिद्धांता ऐप!",
        ],
    ),
]


def normalize_hindi_text(text: str) -> str:
    """Convert ASCII digits (0-59) to Devanagari words and remove punctuation that stalls TTS."""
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


def trim_silence_safe(pcm: np.ndarray, sr: int = SAMPLE_RATE, thresh: float = 0.002) -> np.ndarray:
    active = np.flatnonzero(np.abs(pcm) > thresh)
    if active.size == 0:
        return pcm
    lead = int(0.04 * sr)
    tail = int(0.14 * sr)
    return pcm[max(0, int(active[0]) - lead) : min(len(pcm), int(active[-1]) + tail)]


def normalize_rms(pcm: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    """Keep every sentence at consistent perceived volume across acts."""
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    if rms < 1e-5:
        return pcm
    gain = min(3.0, target_rms / rms)
    return np.clip(pcm * gain, -0.98, 0.98).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", default="Divya", choices=["Divya", "Rohit", "Rani", "Aman"])
    parser.add_argument("--mode", default="expressive", choices=["expressive", "crisp"])
    parser.add_argument("--tempo", type=float, default=1.04, help="Subtle Reel pace lift (1.00 = raw)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tanpura", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("audition_Divya.mp3"))
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is missing.")

    torch.set_num_threads(os.cpu_count() or 4)
    print(f"Loading {REPO} on CPU ({torch.get_num_threads()} threads) | mode={args.mode} | tempo={args.tempo}x")
    model = ParlerTTSForConditionalGeneration.from_pretrained(REPO, token=token)
    prompt_tok = AutoTokenizer.from_pretrained(REPO, token=token)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path, token=token)

    desc_cache = {
        act: desc_tok(tpl.format(speaker=args.speaker), return_tensors="pt")
        for act, tpl in ACT_PROMPTS.items()
    }

    lead_in, sent_gap, scene_gap, outro_tail = 0.30, 0.18, 0.42, 1.10
    parts = [np.zeros(round(lead_in * SAMPLE_RATE), dtype=np.float32)]
    intervals, cursor = [], lead_in

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        chunk_idx = 0
        for s_i, (tag, act, sentences) in enumerate(DEFAULT_SCENES):
            desc_in = desc_cache[act]
            scene_start = cursor
            for c_i, raw_sent in enumerate(sentences):
                sent = normalize_hindi_text(raw_sent)
                # Cap DAC tokens (~86 tokens/sec) proportionally so no chunk can babble or stall
                max_toks = min(950, max(280, int(len(sent) * 11)))
                print(f"[{tag}/{act}] ({len(sent)} chars, cap={max_toks}): {sent}")

                p_in = prompt_tok(sent, return_tensors="pt")
                torch.manual_seed(args.seed + chunk_idx)

                gen_kwargs = {
                    "input_ids": desc_in.input_ids,
                    "attention_mask": desc_in.attention_mask,
                    "prompt_input_ids": p_in.input_ids,
                    "prompt_attention_mask": p_in.attention_mask,
                    "max_new_tokens": max_toks,
                }
                if args.mode == "crisp":
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = 0.62
                    gen_kwargs["top_p"] = 0.90

                with torch.no_grad():
                    gen = model.generate(**gen_kwargs)

                wav_path = work / f"{chunk_idx:02d}_{tag}.wav"
                sf.write(str(wav_path), gen.cpu().numpy().squeeze(), model.config.sampling_rate)

                # Slight pace lift on intro/outro keeps energy up without altering vocal timbre
                act_tempo = args.tempo + (0.03 if act in ("intro", "outro") else 0.0)
                af_tempo = f"atempo={act_tempo:.2f}" if abs(act_tempo - 1.0) > 0.005 else None
                pcm = normalize_rms(trim_silence_safe(decode_pcm(wav_path, af=af_tempo)))

                dur = len(pcm) / SAMPLE_RATE
                print(f"   -> {dur:.2f}s")
                parts.append(pcm)
                cursor += dur

                if c_i < len(sentences) - 1:
                    parts.append(np.zeros(round(sent_gap * SAMPLE_RATE), dtype=np.float32))
                    cursor += sent_gap
                chunk_idx += 1

            intervals.append((scene_start, cursor))
            gap = outro_tail if s_i == len(DEFAULT_SCENES) - 1 else scene_gap
            parts.append(np.zeros(round(gap * SAMPLE_RATE), dtype=np.float32))
            cursor += gap

        voice_bus = np.concatenate(parts)
        raw_wav, pol_wav, mix_wav = work / "raw.wav", work / "pol.wav", work / "mix.wav"
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((np.clip(voice_bus, -1, 1) * 32767).astype("<i2").tobytes())

        # Crisp broadcast voice chain (removes mud at 350 Hz, boosts vocal clarity at 3.2 kHz)
        af = (
            "highpass=f=90,"
            "equalizer=f=350:t=q:w=1.2:g=-2.5,"
            "lowshelf=g=1.2:f=150:w=0.7,"
            "equalizer=f=3200:t=q:w=1.3:g=2.2,"
            "equalizer=f=6800:t=q:w=2.0:g=-1.8,"
            "acompressor=threshold=-18dB:ratio=2.2:attack=18:release=210:makeup=1.8,"
            "alimiter=limit=0.95"
        )
        subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(raw_wav), "-af", af, str(pol_wav)], check=True)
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
    print(f"Saved: {args.out} ({n / SAMPLE_RATE:.1f}s)")


if __name__ == "__main__":
    main()
