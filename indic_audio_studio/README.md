# Indic Audio Studio

Milestone 1 builds the local, CPU-based IndicF5 producer. It writes one isolated bundle per job:
`out/<job_id>/voice_dry.wav` (48 kHz mono PCM_24) and `voice_manifest.json`.

## Setup

- Use Python 3.10 or newer.
- Install the Python packages in `requirements.txt` in the environment intended for this workspace.
- Install FFmpeg separately and make sure `ffmpeg` is on `PATH`.
- Provide `HF_TOKEN` for gated model access, or set `HF_HOME` to an existing cache containing IndicF5.
- Add each referenced speaker's dry `ref_voice.wav` and verbatim `ref_text.txt` under the matching folder in `voices/`. See [voices/README.md](voices/README.md).

## Run a Milestone 1 audition

From the workspace root:

```powershell
python -m engine.synthesize_studio --script scripts_inbox\audition_whisper_shayari.json
python -m engine.synthesize_studio --script scripts_inbox\audition_vrat_katha.json
```

The sample scripts require the speaker recordings named in their `speakers` maps. The baseline
[`synthesize_voice.py`](synthesize_voice.py) remains unchanged; the studio worker is implemented
separately under `engine/`.
