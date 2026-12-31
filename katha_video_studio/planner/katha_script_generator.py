#!/usr/bin/env python3
"""Stage 0: Date-driven Vrat Katha / Gita / Mahabharata dual-output script generator."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests

PLANNER_DIR = Path(__file__).resolve().parent

STYLE_PREFIX = "Indian devotional gouache storybook illustration, warm golden lighting, 16:9 widescreen"
NEGATIVE_PROMPT = (
    "text, letters, watermark, logo, subtitles, signature, frame, border, "
    "extra fingers, extra hands, extra arms, extra legs, fused limbs, missing fingers, "
    "deformed hands, mutated hands, bad anatomy, distorted face, cross-eyed, "
    "bearded woman, woman with beard, mustache on woman, gender swap, "
    "multiple heads, conjoined bodies, floating objects, crowd, many people, "
    "modern clothes, modern buildings, 3D CGI, harsh neon, blurry, low quality"
)
FLUX_SAFETY_SUFFIX = (
    "full detailed environmental background, cinematic storybook scene, "
    "anatomically accurate hands, warm Indian gouache painting, no plain background, no text, no border"
)
BROLL_KEYS = (
    "temple_sanctum", "ganga_sunrise", "lotus_pond", "shiva_lingam",
    "vishnu_lotus", "tulsi_courtyard", "sacred_yajna", "peepal_tree",
    "palace_archway", "floating_diya",
)


def resolve_topic(target_date: dt.date, cal: dict[str, Any]) -> dict[str, Any]:
    date_key = target_date.isoformat()
    if date_key in cal.get("events", {}):
        ev = dict(cal["events"][date_key])
        ev["source"] = "calendar_event"
        ev["date"] = date_key
        return ev

    queue = cal.get("evergreen_queue", [])
    if not queue:
        sys.exit("calendar_events_2027.json has no evergreen_queue fallback.")
    idx = target_date.toordinal() % len(queue)
    ev = dict(queue[idx])
    ev["source"] = "evergreen_fallback"
    ev["date"] = date_key
    return ev


def call_cloudflare_llm(topic: dict[str, Any], num_scenes: int) -> tuple[dict[str, str], list[dict[str, str]]]:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")

    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    sys_prompt = (
        "You are an expert Hindi Katha Vachak scriptwriter and visual director. "
        "Return ONLY valid JSON as an object with two keys: 'character_sheet' and 'scenes'.\n"
        "Example schema:\n"
        "{\n"
        '  "character_sheet": {\n'
        '    "king": "35-year-old bearded Indian king in golden mukut crown and crimson silk dhoti",\n'
        '    "queen": "graceful clean-shaven Indian queen in red and gold silk sari",\n'
        '    "sage": "elderly Indian rishi with long white beard and saffron shawl"\n'
        "  },\n"
        '  "scenes": [\n'
        '    {"act": "narration", "hindi_text": "...", "visual_prompt": "..."}\n'
        "  ]\n"
        "}\n"
        "STRICT RULES:\n"
        "1. hindi_text: 2 warm, natural, respectful Devanagari sentences (22-32 words per scene, no digits, end with '।'). "
        "Every scene must advance the story with NEW events—never repeat or paraphrase earlier scenes. "
        "The final item must have act='moral' summarizing the spiritual takeaway.\n"
        "2. Allow 1-2 interacting characters in rich environmental settings (e.g., king + sage in forest ashram, "
        "king + queen in palace courtyard). Crowds are ALLOWED ONLY as wide distant festival/palace shots or "
        "rear-view silhouettes of devotees in a lantern-lit courtyard (never close-up crowds).\n"
        "3. NO proper character names in visual_prompt. Always reuse exact descriptive phrases from character_sheet, "
        "and ALWAYS include 'clean-shaven' for female characters and children.\n"
        "4. Always name the setting + mood + action first (e.g., 'Wide environmental shot of a dense sunlit forest ashram "
        "where a sad bearded Indian king bows before an elderly white-bearded sage under a banyan tree' — never a generic "
        "'Single king doing namaste'). Ban close-up hands holding objects (use 'a glowing brass oil diya resting on a stone "
        "temple pedestal surrounded by marigold petals' instead of 'hands holding a diya'). NEVER describe holding/cradling infants.\n"
        "5. Rotate shot types: wide establishing shot, medium character shot, and symbolic B-roll close-up "
        "(glowing diyas, lotus pond, temple sanctum, sacred river with zero humans for ~25% of scenes).\n"
        "6. Every recurring character—including children/princes—MUST have their own entry in character_sheet "
        "(e.g., 'prince': 'clean-shaven 8-year-old Indian boy prince in simple saffron kurta, no beard').\n"
        "7. NEVER depict childbirth, baby cradles, holding infants, or close-up multi-armed deities. "
        "Represent birth/blessings with symbolic zero-human B-roll (a glowing lotus blooming in a palace courtyard fountain at sunrise, or a golden temple diya). "
        "Represent deity darshan ONLY as a wide distant temple sanctum silhouette.\n"
        f"8. Optional 'reuse_broll' key: for ~30-40% of scenes (blessings, transitions, prayers, passage of time), "
        f"set \"reuse_broll\" to one of {list(BROLL_KEYS)} instead of inventing a new human scene. "
        f"Leave \"reuse_broll\" as null for unique character-action scenes."
    )
    user_prompt = (
        f"Topic: {topic['title_hi']}\n"
        f"Story Outline: {topic['outline']}\n"
        f"Write exactly {num_scenes} sequential scenes telling this complete story smoothly from beginning to moral."
    )

    max_tokens = min(8192, max(2600, num_scenes * 160))
    payload = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.45,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=180)
    if not r.ok:
        raise RuntimeError(f"Cloudflare LLM HTTP {r.status_code}: {r.text[:600]}")

    resp = r.json().get("result", {}).get("response", "")
    parsed: Any = None
    if isinstance(resp, (dict, list)):
        parsed = resp
    else:
        raw = str(resp).strip()
        match = re.search(r"(\{.*\}|\[.*\])", raw, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"LLM did not return JSON:\n{raw[:500]}")
        block = match.group(0)
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(block)

    if isinstance(parsed, dict):
        char_sheet = parsed.get("character_sheet") or {}
        items = parsed.get("scenes") or parsed.get("items") or parsed.get("story") or []
    elif isinstance(parsed, list):
        char_sheet = {}
        items = parsed
    else:
        raise RuntimeError("Parsed LLM output is invalid.")

    if not isinstance(items, list) or not items:
        raise RuntimeError("Parsed LLM scenes list is empty.")
    return char_sheet, items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dual Katha audio script + visual prompts.")
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (default: tomorrow IST)")
    parser.add_argument("--scenes", type=int, default=10, help="Number of story+moral scenes (4-50, default: 10)")
    parser.add_argument("--out-dir", type=Path, default=Path("out_scripts"), help="Output directory")
    args = parser.parse_args()

    if args.date:
        target_date = dt.date.fromisoformat(args.date)
    else:
        ist_now = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        target_date = (ist_now + dt.timedelta(days=1)).date()

    cal = json.loads((PLANNER_DIR / "calendar_events_2027.json").read_text(encoding="utf-8"))
    shlokas = json.loads((PLANNER_DIR / "shloka_bank.json").read_text(encoding="utf-8"))

    topic = resolve_topic(target_date, cal)
    job_id = f"{target_date.isoformat().replace('-', '')}_{topic['slug']}"
    invocation_text = shlokas.get(topic.get("deity", "ganesh"), shlokas["ganesh"])

    num_scenes = max(4, min(50, args.scenes))
    print(f"Resolved [{topic['source']}] for {topic['date']}: {topic['title_hi']} ({num_scenes} scenes) -> {job_id}", flush=True)
    character_sheet, story_items = call_cloudflare_llm(topic, num_scenes=num_scenes)

    audio_scenes: list[dict[str, Any]] = [
        {
            "tag": "invocation_01",
            "act": "shloka",
            "speaker": "chanter",
            "text": invocation_text,
        }
    ]
    visual_scenes: dict[str, str] = {
        "invocation_01": (
            "Wide establishing shot of an ancient Indian sandstone temple sanctum at dawn with a glowing brass oil diya, "
            "marigold garlands, soft incense smoke rising in golden sunbeams, zero humans, peaceful sacred mood."
        )
    }

    broll_scenes: dict[str, str] = {"invocation_01": "temple_sanctum"}
    for idx, item in enumerate(story_items, 1):
        act = "moral" if (item.get("act") == "moral" or idx == len(story_items)) else "narration"
        tag = f"moral_{idx:02d}" if act == "moral" else f"katha_{idx:02d}"
        audio_scenes.append({
            "tag": tag,
            "act": act,
            "speaker": "narrator",
            "text": str(item["hindi_text"]).strip(),
        })
        visual_scenes[tag] = str(item["visual_prompt"]).strip()
        rb = str(item.get("reuse_broll") or "").strip()
        if rb in BROLL_KEYS:
            broll_scenes[tag] = rb

    audio_script = {
        "job_id": job_id,
        "profile": "vrat_katha",
        "brand_hint": "bhakti_sanctum",
        "speakers": {
            "chanter": "voices/mantra_chanter",
            "narrator": "voices/katha_narrator",
        },
        "scenes": audio_scenes,
    }
    visual_prompts = {
        "job_id": job_id,
        "title_hi": topic["title_hi"],
        "style_prefix": STYLE_PREFIX,
        "negative_prompt": NEGATIVE_PROMPT,
        "flux_safety_suffix": FLUX_SAFETY_SUFFIX,
        "character_sheet": character_sheet,
        "broll_scenes": broll_scenes,
        "scenes": visual_scenes,
    }

    out_dir = args.out_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    script_file = out_dir / f"{job_id}.json"
    prompts_file = out_dir / "visual_prompts.json"

    script_file.write_text(json.dumps(audio_script, ensure_ascii=False, indent=2), encoding="utf-8")
    prompts_file.write_text(json.dumps(visual_prompts, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote audio script   -> {script_file}", flush=True)
    print(f"Wrote visual prompts -> {prompts_file}", flush=True)


if __name__ == "__main__":
    main()
