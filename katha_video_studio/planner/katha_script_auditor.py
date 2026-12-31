#!/usr/bin/env python3
"""Stage 0.5: Two-layer deterministic + LLM auditor for Hindi narration and visual prompts."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests

PLANNER_DIR = Path(__file__).resolve().parent

LATIN_RE = re.compile(r"[A-Za-z]+")
DIGIT_RE = re.compile(r"\d+")
MULTISPACE_RE = re.compile(r"\s+")
SCENE_LABEL_RE = re.compile(r"^(?:Scene\s*\d+\s*[:\-]\s*)", flags=re.IGNORECASE)

CROWD_TERMS = ("crowd", "villagers", "subjects", "group of", "people rejoicing", "gathering", "army")
HAND_RISK_TERMS = ("holding baby", "holding infant", "cradling", "embracing", "hugging")
RISKY_PROP_TERMS = ("cradle", "newborn", "infant", "baby", "four arms", "four-armed", "conch and chakra")
FEMALE_CHILD_RE = re.compile(r"(?<!clean-shaven\s)\b(woman|queen|goddess|girl|child)\b", flags=re.IGNORECASE)


def deterministic_clean_hindi(text: str) -> tuple[str, list[str]]:
    """Apply safe mechanical punctuation & formatting fixes for IndicF5 + Devanagari captions."""
    notes: list[str] = []
    cleaned = text.strip()
    cleaned = cleaned.replace("—", ", ").replace("–", " से ").replace('"', "").replace("'", "")
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()

    if cleaned.endswith("."):
        cleaned = cleaned[:-1].rstrip() + "।"
        notes.append("Replaced trailing '.' with '।'.")
    elif cleaned and cleaned[-1] not in ("।", "?", "!"):
        cleaned += "।"
        notes.append("Added missing trailing '।'.")

    if "." in cleaned:
        cleaned = cleaned.replace(".", "।")
        notes.append("Converted mid-sentence '.' to '।'.")

    cleaned = re.sub(r"\s+([,।?!])", r"\1", cleaned)
    cleaned = re.sub(r",([^\s])", r", \1", cleaned)

    if LATIN_RE.search(cleaned):
        notes.append(f"WARNING: Latin/English text detected: {LATIN_RE.findall(cleaned)}")
    if DIGIT_RE.search(cleaned):
        notes.append(f"WARNING: Raw digits detected: {DIGIT_RE.findall(cleaned)}")

    words = cleaned.split()
    if len(words) < 6:
        notes.append(f"WARNING: Very short scene ({len(words)} words) — risk of short IndicF5 clip.")
    elif len(words) > 36:
        notes.append(f"WARNING: Long scene ({len(words)} words) — risk of IndicF5 cadence drift.")

    cleaned = re.sub(r"[,;:]+\s*।", "।", cleaned)

    return cleaned, notes


def deterministic_clean_visual(prompt: str, character_sheet: dict[str, str]) -> tuple[str, list[str]]:
    """Enforce clean-shaven descriptors, strip stray labels, and flag crowd/hand-risk wording."""
    notes: list[str] = []
    cleaned = prompt.strip().strip('"\'[]()')
    cleaned = SCENE_LABEL_RE.sub("", cleaned)
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()

    # Auto-inject 'clean-shaven' before female/child nouns to prevent beard-bleed
    if FEMALE_CHILD_RE.search(cleaned):
        cleaned = FEMALE_CHILD_RE.sub(r"clean-shaven \1", cleaned)
        notes.append("Auto-injected 'clean-shaven' before female/child subject.")

    lower = cleaned.lower()
    found_crowds = [t for t in CROWD_TERMS if t in lower]
    if found_crowds and not any(ok in lower for ok in ("silhouette", "rear-view", "distant view", "from behind")):
        notes.append(f"WARNING: Close-up crowd term(s) remain in visual_prompt: {found_crowds}")

    found_hands = [t for t in HAND_RISK_TERMS if t in lower]
    if found_hands:
        notes.append(f"WARNING: Risky hand-contact term(s) remain in visual_prompt: {found_hands}")

    found_props = [t for t in RISKY_PROP_TERMS if t in lower]
    if found_props:
        notes.append(f"WARNING: Unreliable prop/deity term(s) remain in visual_prompt: {found_props}")

    return cleaned, notes


def llm_audit_and_fix(
    audio_script: dict[str, Any],
    visual_prompts: dict[str, Any],
    topic_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run a strict low-temperature Cloudflare LLM critic over story lore, Hindi grammar, and visual guardrails."""
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not token:
        raise RuntimeError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN.")

    model = os.getenv("CLOUDFLARE_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    editable_scenes = [
        {
            "tag": sc["tag"],
            "act": sc["act"],
            "hindi_text": sc["text"],
            "visual_prompt": visual_prompts.get("scenes", {}).get(sc["tag"], ""),
        }
        for sc in audio_script["scenes"]
        if sc["tag"] != "invocation_01"
    ]

    sys_prompt = (
        "You are a strict Senior Hindi Katha Editor, Hindu festival fact-checker, and AI Art Director. "
        "Audit the provided Vrat Katha / Gita / Mahabharata script and visual prompts for:\n"
        "1. Festival & lore accuracy (matches the required title, deity, and traditional story outline).\n"
        "2. Pure, natural, respectful Devanagari Hindi (fix wrong gender/verb agreement, remove English/digits, "
        "insert natural breath commas ',' and end sentences with '।', 12-24 words per scene).\n"
        "3. Visual prompt guardrails:\n"
        "   - Strip ALL proper character names and replace them with exact descriptors from character_sheet.\n"
        "   - Allow 1-2 interacting characters in rich environmental settings (king + sage in forest, king + queen in courtyard). "
        "     Crowds are ALLOWED ONLY as wide distant festival/palace shots or rear-view silhouettes in a lantern-lit courtyard "
        "     (never close-up crowds).\n"
        "   - Enforce 'clean-shaven' for all women, queens, goddesses, and children.\n"
        "   - Ban close-up hands holding objects (rewrite 'hands holding a diya' to 'a glowing brass oil diya resting on a stone "
        "     temple pedestal surrounded by marigold petals'). NEVER describe holding/cradling infants.\n"
        "4. STRICT SUBJECT-TO-NARRATION SYNC & ENVIRONMENTAL FRAMING:\n"
        "   - Compare hindi_text against visual_prompt for EVERY scene.\n"
        "   - Always name the setting + mood + action first (e.g., 'Wide environmental shot of a dense sunlit forest ashram "
        "     where a sad bearded Indian king bows before an elderly white-bearded sage under a banyan tree' — never a generic "
        "     'Single king doing namaste').\n"
        "   - If hindi_text talks about a child/son/prince, ensure a clean-shaven 8-year-old Indian boy is the subject (never the adult king).\n"
        "   - If visual_prompt mentions a cradle, baby, newborn, or close-up multi-armed deity, REWRITE it into a zero-human symbolic B-roll shot "
        "(blooming lotus, glowing brass diya on a stone pedestal, sunlit temple sanctum, or sacred river).\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "status": "PASS" | "FIXED" | "FAIL",\n'
        '  "festival_match": true | false,\n'
        '  "issues_found": ["short description of each issue found and fixed"],\n'
        '  "corrected_scenes": [{"tag": "...", "hindi_text": "...", "visual_prompt": "..."}]\n'
        "}"
    )

    user_payload = {
        "expected_title_hi": visual_prompts.get("title_hi", ""),
        "expected_event": topic_meta or {},
        "character_sheet": visual_prompts.get("character_sheet", {}),
        "scenes": editable_scenes,
    }

    max_tokens = min(8192, max(3000, len(editable_scenes) * 165))
    r = requests.post(
        url,
        headers=headers,
        json={
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.1,
        },
        timeout=180,
    )
    if not r.ok:
        raise RuntimeError(f"Cloudflare LLM HTTP {r.status_code}: {r.text[:600]}")

    resp = r.json().get("result", {}).get("response", "")
    if isinstance(resp, dict):
        return resp

    raw = str(resp).strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Auditor LLM did not return JSON:\n{raw[:500]}")

    block = match.group(0)
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        return ast.literal_eval(block)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and auto-correct a generated Katha job folder.")
    parser.add_argument("--job-dir", type=Path, required=True, help="Folder containing <job_id>.json and visual_prompts.json")
    parser.add_argument("--date", type=str, default=None, help="Optional YYYY-MM-DD to cross-check against calendar_events_2027.json")
    parser.add_argument("--skip-llm", action="store_true", help="Run only Layer 1 deterministic checks (0 Neurons)")
    args = parser.parse_args()

    prompts_path = args.job_dir / "visual_prompts.json"
    if not prompts_path.is_file():
        sys.exit(f"Missing visual_prompts.json in {args.job_dir}")

    visual_prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    job_id = visual_prompts["job_id"]
    script_path = args.job_dir / f"{job_id}.json"
    if not script_path.is_file():
        sys.exit(f"Missing audio script: {script_path}")

    audio_script = json.loads(script_path.read_text(encoding="utf-8"))
    shlokas = json.loads((PLANNER_DIR / "shloka_bank.json").read_text(encoding="utf-8"))

    topic_meta = None
    cal_path = PLANNER_DIR / "calendar_events_2027.json"
    if args.date and cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        topic_meta = cal.get("events", {}).get(args.date)

    raw_backup = args.job_dir / f"{job_id}.raw.json"
    if not raw_backup.exists():
        raw_backup.write_text(script_path.read_text(encoding="utf-8"), encoding="utf-8")

    report: dict[str, Any] = {"job_id": job_id, "layer1_notes": {}, "layer2_audit": None}

    # --- Layer 2: Strict LLM Fact, Grammar & Visual Guardrails Critic ---
    if not args.skip_llm:
        print(f"[Layer 2] Auditing lore, Hindi grammar & visual prompts for {job_id}...", flush=True)
        audit = llm_audit_and_fix(audio_script, visual_prompts, topic_meta)
        report["layer2_audit"] = {
            "status": audit.get("status"),
            "festival_match": audit.get("festival_match"),
            "issues_found": audit.get("issues_found", []),
        }
        if audit.get("status") == "FAIL" or audit.get("festival_match") is False:
            (args.job_dir / "audit_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            sys.exit(f"AUDIT FAILED for {job_id}. Review {args.job_dir / 'audit_report.json'}")

        fix_map = {item["tag"]: item for item in audit.get("corrected_scenes", []) if "tag" in item}
        for sc in audio_script["scenes"]:
            tag = sc["tag"]
            if tag == "invocation_01" or tag not in fix_map:
                continue
            sc["text"] = str(fix_map[tag]["hindi_text"]).strip()
            if fix_map[tag].get("visual_prompt"):
                visual_prompts["scenes"][tag] = str(fix_map[tag]["visual_prompt"]).strip()

    # --- Layer 1: Deterministic Gate (runs AFTER LLM so final output is 100% clean) ---
    print("[Layer 1] Running deterministic Hindi, shloka-lock & visual guardrail checks...", flush=True)
    valid_shlokas = set(shlokas.values())
    char_sheet = visual_prompts.get("character_sheet", {})

    for sc in audio_script["scenes"]:
        tag = sc["tag"]
        scene_notes: list[str] = []
        if tag == "invocation_01":
            if sc["text"] not in valid_shlokas:
                scene_notes.append("WARNING: invocation_01 is not in verified shloka_bank.json.")
        else:
            cleaned_hi, hi_notes = deterministic_clean_hindi(sc["text"])
            sc["text"] = cleaned_hi
            scene_notes.extend(hi_notes)

        v_prompt = visual_prompts.get("scenes", {}).get(tag)
        if v_prompt:
            cleaned_vis, vis_notes = deterministic_clean_visual(v_prompt, char_sheet)
            visual_prompts["scenes"][tag] = cleaned_vis
            scene_notes.extend(vis_notes)
        else:
            scene_notes.append("WARNING: Missing matching visual_prompt.")

        if scene_notes:
            report["layer1_notes"][tag] = scene_notes

    # Drop any repeated scenes caused by LLM repetition loops
    seen_texts: set[str] = set()
    unique_scenes = []
    for sc in audio_script["scenes"]:
        key = sc["text"].strip()
        if sc["tag"] != "invocation_01" and key in seen_texts:
            report["layer1_notes"].setdefault(sc["tag"], []).append(
                "DROPPED: Duplicate hindi_text from LLM repetition loop."
            )
            visual_prompts.get("scenes", {}).pop(sc["tag"], None)
            continue
        seen_texts.add(key)
        unique_scenes.append(sc)
    audio_script["scenes"] = unique_scenes

    script_path.write_text(json.dumps(audio_script, ensure_ascii=False, indent=2), encoding="utf-8")
    prompts_path.write_text(json.dumps(visual_prompts, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = args.job_dir / "audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    issues = len((report["layer2_audit"] or {}).get("issues_found", [])) + len(report["layer1_notes"])
    print(f"AUDIT COMPLETE ({issues} note(s)/fix(es)) -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
