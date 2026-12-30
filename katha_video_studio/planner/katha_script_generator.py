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

STYLE_PREFIX = (
    "Warm Indian devotional storybook illustration, painterly gouache and golden temple lighting, "
    "rich traditional colors, serene spiritual atmosphere, 16:9 widescreen composition."
)
NEGATIVE_PROMPT = (
    "text, letters, watermark, logo, subtitles, distorted faces, extra fingers, "
    "modern buildings, 3D CGI, harsh neon"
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


def call_cloudflare_llm(topic: dict[str, Any], num_scenes: int) -> list[dict[str, str]]:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")

    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    sys_prompt = (
        "You are an expert Hindi Katha Vachak scriptwriter and visual director. "
        "Return ONLY valid JSON: a list of objects, each with keys 'act' ('narration' or 'moral'), "
        "'hindi_text' (1-2 warm, natural, respectful Devanagari sentences, 14-24 words max, no digits), "
        "and 'visual_prompt' (20-35 word English illustration description of the setting, character action, "
        "lighting, and camera angle; no text or captions). "
        "The final item must have act='moral' summarizing the spiritual takeaway."
    )
    user_prompt = (
        f"Topic: {topic['title_hi']}\n"
        f"Story Outline: {topic['outline']}\n"
        f"Write exactly {num_scenes} sequential scenes telling this complete story smoothly from beginning to moral."
    )

    payload = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 2200,
        "temperature": 0.5,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=120)
    if not r.ok:
        raise RuntimeError(f"Cloudflare LLM HTTP {r.status_code}: {r.text[:600]}")

    resp = r.json().get("result", {}).get("response", "")
    if isinstance(resp, list) and resp:
        return resp
    if isinstance(resp, dict):
        for key in ("scenes", "items", "story"):
            if isinstance(resp.get(key), list) and resp[key]:
                return resp[key]

    raw = str(resp).strip()
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"LLM did not return a JSON array:\n{raw[:500]}")

    block = match.group(0)
    try:
        items = json.loads(block)
    except json.JSONDecodeError:
        items = ast.literal_eval(block)

    if not isinstance(items, list) or not items:
        raise RuntimeError("Parsed LLM output is empty.")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dual Katha audio script + visual prompts.")
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (default: tomorrow IST)")
    parser.add_argument("--scenes", type=int, default=10, help="Number of story+moral scenes (default: 10)")
    parser.add_argument("--out-dir", type=Path, default=Path("out_scripts"), help="Output directory")
    args = parser.parse_args()

    if args.date:
        target_date = dt.date.fromisoformat(args.date)
    else:
        # Default to tomorrow so you can publish 24h before a Vrat for YouTube SEO
        ist_now = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        target_date = (ist_now + dt.timedelta(days=1)).date()

    cal = json.loads((PLANNER_DIR / "calendar_events_2027.json").read_text(encoding="utf-8"))
    shlokas = json.loads((PLANNER_DIR / "shloka_bank.json").read_text(encoding="utf-8"))

    topic = resolve_topic(target_date, cal)
    job_id = f"{target_date.isoformat().replace('-', '')}_{topic['slug']}"
    invocation_text = shlokas.get(topic.get("deity", "ganesh"), shlokas["ganesh"])

    print(f"Resolved [{topic['source']}] for {topic['date']}: {topic['title_hi']} -> job_id={job_id}", flush=True)
    story_items = call_cloudflare_llm(topic, num_scenes=max(4, min(30, args.scenes)))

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
            "An ancient Indian sandstone temple sanctum at dawn with a glowing brass oil diya, "
            "marigold garlands, soft incense smoke rising in golden sunbeams, peaceful sacred mood."
        )
    }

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
