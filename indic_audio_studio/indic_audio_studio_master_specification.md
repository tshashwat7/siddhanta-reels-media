# Master Specification: Indic Audio Studio (Multi-Mode Hindi/Sanskrit Voice & Vocal Producer)

## 1. Project Vision & Decoupled Architecture

**Indic Audio Studio** is a standalone, **$0 / zero-paid-API** dry voice and vocal production workspace designed to generate three distinct Hindi and Sanskrit audio formats:

1. **Intimate Spoken & Whisper (`whisper_shayari`, `conversation`)** — Breathy late-night Hindi/Urdu *shayari*, romantic stories, and 2-speaker dialogues.
2. **Devotional Recitation (`mantra_shloka`, `vrat_katha`)** — Calm, resonant Sanskrit shlokas, mantras, Sunderkand *paath*, and long-form Vrat Katha combining warm storytelling narration with solemn chanting in a single job.
3. **Sung Vocal & Track Branch (`singing/`)** — Monetization-safe original sung bhajans and Bollywood-style tracks (via open-weight AI music generation) plus exact traditional Aartis/Sunderkand vocal stems (via Guide Vocal + RVC).

### Producer / Consumer Separation (Zero Code Coupling)

* **`indic_audio_studio` (This Workspace — Producer):** Owns *only* voice/vocal synthesis, phonetic normalization, dry vocal polishing, and emitting a standardized **`voice_dry.wav` + `voice_manifest.json`** bundle. **Zero** background music generation, **zero** `lofi_studio` imports, and **zero** Video Studio code.
* **`lofi_studio` (Downstream Consumer):** Reads `voice_manifest.json` via a lightweight adapter (`voice_bed_combiner.py`) to generate the requested backing (`lofi_bed`, `drone_only`, `beat_locked_backing`, or `master_only`), apply spatial reverb & pause-swell ducking, master to `-14.0 LUFS`, and hand off to Video Studio.
* **Strict Production Isolation:** Never modify `siddhanta-reels-media` (production Panchang Reels) or `lofi_studio`'s existing 7-day `Harmony House` / `mashup_studio` pipelines.
* **Zero Local Disk Bloat:**
  * Reuse the existing `HF_HOME` cache for `ai4bharat/IndicF5` (~1.5–2 GB) so model weights are never duplicated on disk.
  * Run heavy generative music models (**ACE-Step**) strictly on free **Google Colab / Kaggle T4 GPUs** (0 MB local model storage), saving finished stems to Drive.

---

## 2. Target Workspace Architecture (`indic_audio_studio/`)

```text
indic_audio_studio/
├── profiles/
│   ├── whisper_shayari.json      # Slow 0.84–0.90x, low RMS gate (0.0015), warm de-essed EQ
│   ├── conversation.json         # 2-speaker turn-taking with tight 0.15–0.25s natural gaps
│   ├── mantra_shloka.json        # Slow 0.82–0.88x, nfe_step=24–32, 65 Hz HPF, chest warmth
│   └── vrat_katha.json           # Mixed mode: warm narrator scenes + solemn shloka scenes
├── voices/
│   ├── whisper_f/                # ref_voice.wav (<=12s dry breathy) + verbatim ref_text.txt
│   ├── whisper_m/                # Optional second speaker for romantic conversations
│   ├── katha_narrator/           # Warm, unhurried devotional storytelling reference
│   └── mantra_chanter/           # Slow, resonant, unaccompanied chanting reference
├── dicts/
│   ├── sanskrit_phonetics.json   # Overrides for visarga (ः), conjuncts (क्ष/ज्ञ/श्र), mantras
│   └── urdu_shayari.json         # Soft nukta / poetic Hindi-Urdu pronunciation overrides
├── engine/
│   ├── synthesize_studio.py      # Multi-speaker, profile-driven IndicF5 CPU worker
│   ├── text_normalizer.py        # Profile-aware text prep, number expansion & line chunker
│   └── manifest_builder.py       # Measures voice physics (LUFS/RMS/band) & writes voice_manifest.json
├── singing/
│   ├── ace_step_bhajan.ipynb     # Free Colab/Kaggle T4 notebook for original sung tracks
│   └── rvc_vocal_convert.py      # Local CPU Guide Vocal -> RVC dry vocal stem + manifest emitter
├── scripts_inbox/                # Input JSON scripts (stories, shayari, Vrat Katha, mantras)
└── out/                          # Isolated job bundles: voice_dry.wav + voice_manifest.json
```

---

## 3. Core Engine 1: Upgraded IndicF5 Studio Worker (`engine/synthesize_studio.py`)

Forked from the validated production `synthesize_voice.py` baseline and extended for multi-speaker, multi-mood synthesis.

### 3.1 Runtime & Model Loading (Validated Baseline)

* **Model:** `ai4bharat/IndicF5` loaded via `transformers.AutoModel.from_pretrained(..., trust_remote_code=True, low_cpu_mem_usage=False)`.
* **Direct Inference Path:** Unwraps `_orig_mod` on `model.ema_model` and `model.vocoder`, calling `f5_tts.infer.utils_infer.infer_process` with `mel_spec_type="vocos"` and `device="cpu"`, with automatic fallback to `model(...)` if internal attributes differ.
* **CPU & Auth/Offline Handling:**
  * Sets `TORCH_COMPILE_DISABLE=1`, `torch.set_num_threads(os.cpu_count() or 4)`, and runs inside `torch.no_grad()`.
  * Uses `HF_TOKEN` to authenticate gated repo access; if `HF_TOKEN` is absent and `HF_HOME/hub/models--ai4bharat--IndicF5/snapshots` exists, switches automatically to `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`.
* **Sample Rates:** Native synthesis at `24,000 Hz` (`INDICF5_SR`); assembly, dry DSP, and export at `48,000 Hz` mono WAV (`PCM_24`, matching `lofi_studio`'s native `RENDER_SR = 48000` with zero downstream resampling).

### 3.2 Multi-Speaker Input Payload (`scripts_inbox/*.json`)

```json
{
  "job_id": "vrat_katha_001",
  "profile": "vrat_katha",
  "brand_hint": "lofi_whispers",
  "speakers": {
    "narrator": "voices/katha_narrator",
    "chanter": "voices/mantra_chanter"
  },
  "scenes": [
    {"tag": "invocation", "act": "shloka", "speaker": "chanter", "text": "ॐ गजाननं भूतगणादि सेवितम्।"},
    {"tag": "katha_01", "act": "narration", "speaker": "narrator", "text": "एक समय की बात है..."}
  ]
}
```

* **Per-Job Speaker Conditioning Cache:** Each unique speaker referenced in `scenes` has its `ref_voice.wav` cropped to max 12s, converted to 24 kHz mono WAV, normalized (`highpass=f=80,loudnorm=I=-18:TP=-1.5` or `f=65` for deep chant), and passed through `preprocess_ref_audio_text(...)` **once per job**, reusing the conditioned tensors across all scenes for that speaker.
* **Deterministic Cache Key (`script_hash`):** First 12 hex characters of SHA-256 over canonicalized UTF-8 JSON (`ensure_ascii=False, separators=(",", ":")`) including profile, speakers, and normalized scenes.

### 3.3 Profile Packs (`profiles/*.json`)

Unlocks the production `0.90` speed clamp down to `0.80` and allows per-act `nfe_step`, `rms_floor`, edge trim, and FFmpeg dry mastering chains:

| Profile | Acts | `speed_mult` | `cfg_strength` | `nfe_step` | `post_gap` | `rms_floor` | Dry Mastering EQ / Dynamics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`whisper_shayari`** | `whisper`, `couplet`, `pause` | `0.84–0.90` | `2.1–2.3` | `24` | `1.50–2.50s` | `0.0015` | `highpass=f=90`, LPF `7500 Hz`, gentle de-ess `-2.0 dB @ 6200 Hz`, soft comp (`ratio=1.5`, `makeup=1.0`), `alimiter=0.95` |
| **`conversation`** | `turn_a`, `turn_b`, `beat` | `0.90–0.96` | `2.0–2.2` | `16–20` | `0.15–0.28s` | `0.0020` | `highpass=f=85`, `-1.2 dB @ 340 Hz`, `+0.8 dB @ 3000 Hz`, comp (`ratio=1.8`), `alimiter=0.95` |
| **`mantra_shloka`** | `shloka`, `mantra`, `om` | `0.82–0.88` | `2.3–2.5` | `24–32` | `0.65–1.00s` | `0.0030` | `highpass=f=65` (preserves chest resonance), no 340 Hz cut, `+0.6 dB @ 2800 Hz`, comp (`ratio=1.8`), `alimiter=0.95` |
| **`vrat_katha`** | `narration`, `shloka`, `moral` | `0.92` (narr) / `0.85` (shloka) | `2.0` / `2.4` | `16` / `24` | `0.45s` / `0.85s` | `0.0030` | `highpass=f=75`, `-1.0 dB @ 340 Hz`, `+1.0 dB @ 3000 Hz`, comp (`ratio=1.9`), `alimiter=0.95` |

### 3.4 Text Normalization & Speech-Craft (`engine/text_normalizer.py`)

* **Core Rules:** Expands 1–2 digit numerals (`0–59`) to Devanagari (`HINDI_NUMS`), converts `—` to `,` and `–` to `से`, collapses whitespace, and applies profile-specific phonetic dictionary overrides (`dicts/sanskrit_phonetics.json` or `dicts/urdu_shayari.json`).
* **Line-Level Chunking Mandate:**
  * **Shlokas / Sunderkand *Paath*:** One *chaupai* line or one *shloka* half (*ardhali*) per scene so flow-matching cadence never drifts. Split heavy Sanskrit *samasa* compounds with commas/spaces at natural breath points.
  * **Shayari:** One couplet line (*misra*) per scene so `post_gap` creates dramatic late-night breathing room for `lofi_studio` pause-swell ducking.
* **Edge Trimming (`trim_and_soften`):** Active threshold `0.0010` (whisper) / `0.0015` (standard), `45 ms` pre-roll, `200 ms` post-roll (protects trailing Devanagari syllables and soft breath tails), `20 ms` linear edge fades.

---

## 4. Producer Handoff Contract (`voice_manifest.json`)

Every job in `indic_audio_studio` (whether IndicF5, RVC, or ACE-Step) writes two files into `out/<job_id>/`:
1. **`voice_dry.wav`** — `48,000 Hz`, `PCM_24`, dry pre-polished vocal stem (or stereo full mix for ACE-Step `master_only`).
2. **`voice_manifest.json`** — carries measured audio physics, scene timestamps, and a `music_brief` telling `lofi_studio` exactly what backing mode to generate.

### 4.1 Supported `backing_mode` Routing for `lofi_studio`

| Content Type | `backing_mode` | What `lofi_studio` Generates / Does |
| :--- | :--- | :--- |
| **Whisper / Shayari / Conversations** | `"lofi_bed"` | Generates a duration-matched sparse instrumental (`monsoon_soft_piano`, `emotional_rainy_guitar`, or `bansuri_sleep_flute`) with capped melody/drum density, adds hall reverb, and ducks/swells around `scenes`. |
| **Mantra / Shloka / Vrat Katha** | `"drone_only"` | Bypasses jazz chords and drums completely; generates only a static root-key tanpura/pad drone (plus optional soft room air) and applies hall reverb + gentle ducking. |
| **RVC Dry Sung Bhajan Stem** | `"beat_locked_backing"` | Uses `target_bpm` and `key_camelot` to build key-matched bass/pads and soft percussion around the vocal stem. |
| **ACE-Step Full Generated Song** | `"master_only"` | Generates **no** extra instruments; runs `-14.0 LUFS` mastering and wraps `manifest.json` + `audio_dna` for Video Studio. |

### 4.2 Reference `voice_manifest.json` Schema

```json
{
  "schema_version": 1,
  "producer": "indic_audio_studio",
  "job_id": "shayari_monsoon_001",
  "script_hash": "a1b2c3d4e5f6",
  "content_type": "whisper_shayari",
  "brand_hint": "lofi_whispers",

  "audio": {
    "file": "voice_dry.wav",
    "sample_rate": 48000,
    "channels": 1,
    "duration_sec": 184.6,
    "pre_polished": true
  },

  "voice_physics": {
    "integrated_lufs": -18.5,
    "rms_dbfs": -19.2,
    "dominant_band_hz": [220, 3400],
    "speech_duty_cycle": 0.64,
    "recommended_reverb": {
      "style": "intimate_hall",
      "decay_sec": 3.4,
      "wet": 0.28,
      "pre_delay_ms": 25
    }
  },

  "music_brief": {
    "backing_mode": "lofi_bed",
    "genre_key": "rainy_guitar",
    "suggested_recipe": "emotional_rainy_guitar",
    "target_bpm": 68.0,
    "key_camelot": "6A",
    "drum_level_cap": 0.30,
    "melody_density_cap": 0.12,
    "ambient": { "rain": 0.025, "vinyl": 0.015 },
    "ducking": {
      "depth_db": -6.5,
      "attack_ms": 25,
      "release_ms": 380
    },
    "intro_music_lead_sec": 6.0,
    "outro_music_tail_sec": 8.0
  },

  "scenes": [
    {
      "tag": "couplet_01",
      "act": "whisper",
      "speaker": "whisper_f",
      "start": 0.25,
      "end": 9.80,
      "duration": 9.55,
      "text": "बारिश की बूँदों में आज फिर तेरा नाम सुनाई दिया..."
    }
  ]
}
```

---

## 5. Core Engine 2: Singing Branch (`singing/`)

Because `IndicF5` is a spoken-word model with no pitch ($F_0$/MIDI) or tempo grid, sung tracks use two dedicated $0 workflows that emit the same `voice_manifest.json` contract:

### 5.1 Track A — Original Sung Bhajans & Bollywood-Style Tracks (`ace_step_bhajan.ipynb`)

* **Engine:** **ACE-Step** (open-weight, Apache 2.0) running on free **Google Colab / Kaggle T4 GPU** (~20–40s per 3–4 min song).
* **Input Format:** Structured lyrics (`[verse]`, `[chorus]`) written in **phonetic Romanized Hindi** (cleaner pronunciation than raw Devanagari) + style tags (e.g., *"devotional Hindi bhajan, slow 72 BPM, warm female vocal, tanpura, bansuri, soft tabla, temple reverb"*).
* **Quality Workflow:** Generate 3–5 candidate takes per lyric set, ear-audit Hindi pronunciation (use repaint/inpaint on slurred words), optionally pass the vocal stem through RVC to lock a consistent channel singer identity, and emit `voice_manifest.json` with `"backing_mode": "master_only"` for `lofi_studio` mastering + Video Studio handoff.

### 5.2 Track B — Exact Traditional Aartis & Sunderkand Melodies (`rvc_vocal_convert.py`)

* **Engine:** Dry **sung guide vocal** (in-tune, crisp Sanskrit diction—not a hum) → local CPU **RVC** (`rmvpe` pitch extractor, ~1.5–3× real time on CPU) to convert timbre to a consistent brand singer `.pth` model.
* **Handoff:** Emits `voice_dry.wav` + `voice_manifest.json` with `"backing_mode": "beat_locked_backing"` (or `"drone_only"`), passing `target_bpm` and `key_camelot` to `lofi_studio`.

---

## 6. Reference Voice Recording Guidelines (`voices/`)

For IndicF5 to deliver authentic whispers or chants, the reference clip dictates 80% of the output prosody:

* **Duration:** 8–12 seconds of continuous, natural delivery.
* **Acoustic Purity:** 100% dry, unaccompanied voice—**zero** background tanpura, bells, rain, or music (background instruments in `ref_voice.wav` cause IndicF5 to hallucinate noise).
* **Transcript Match:** `ref_text.txt` must be the exact verbatim Devanagari transcript of `ref_voice.wav`, including punctuation where pauses occur.
* **Persona Separation:** Maintain distinct folders for `whisper_f`, `whisper_m`, `katha_narrator`, and `mantra_chanter` rather than reusing an energetic Reels narrator clip.

---

## 7. Phased Implementation Roadmap (For the New Notebook)

* **Milestone 1 — Core Multi-Profile IndicF5 Producer:** Build `engine/synthesize_studio.py`, `engine/text_normalizer.py`, `engine/manifest_builder.py`, all 4 `profiles/*.json`, `dicts/*.json`, and 2 audition scripts (1 romantic whisper/shayari dialogue + 1 mantra & Vrat Katha sample). Verify `voice_dry.wav` (48 kHz) + `voice_manifest.json` output on CPU.
* **Milestone 2 — Singing Branch (`singing/`):** Build `ace_step_bhajan.ipynb` for Colab/Kaggle T4 (`master_only` manifest) and `rvc_vocal_convert.py` for local Guide Vocal + RVC (`beat_locked_backing` / `drone_only` manifest).
* **Milestone 3 — `lofi_studio` Consumer Adapter (Back in `lofi_studio` Notebook):** Add a single lightweight `voice_bed_combiner.py` inside `lofi_studio` that consumes `voice_manifest.json`, renders the requested `backing_mode`, masters to `-14.0 LUFS`, and outputs a standard Video Studio `manifest.json`.