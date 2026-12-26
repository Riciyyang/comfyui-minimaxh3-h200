"""Director & Storyboard pipeline: Novel -> story.json, script.json, scenes.json, shots.json, continuity.json.

Supports:
1. Primary authorized MiniMax-M3 live planning mode (requires MINIMAX_API_KEY in env).
2. Explicit structured storyboard import / validation / continuity-repair mode (for offline testing or user-edited JSONs,
   always clearly recording provenance so fixture/manual inputs are NEVER misrepresented as M3 output).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.continuity import repair_continuity_conflicts, validate_continuity
from src.llm_client import DirectorLLMClient
from src.paths import atomic_write_json, ensure_within_project

SCHEMA_VERSION = "1.0.0"

REQUIRED_SHOT_FIELDS = (
    "scene_id",
    "shot_id",
    "duration_sec",
    "character_ids",
    "action_beats",
    "expression",
    "dialogue",
    "shot_size",
    "camera_angle",
    "focal_length_intent",
    "camera_movement",
    "blocking_and_eyeline",
    "lighting",
    "scene_asset_id",
    "prop_ownership",
    "start_state",
    "end_state",
    "transition",
    "positive_prompt",
    "negative_prompt",
    "reference_frames",
    "seed",
    "source_paragraphs",
)


class StoryboardValidationError(ValueError):
    """Raised when story/script/scenes/shots JSON fails schema or traceability checks."""


def split_novel_paragraphs(novel_text: str) -> list[dict[str, Any]]:
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n|\r?\n", novel_text.strip()) if p.strip()]
    return [{"paragraph_id": f"P{i+1:02d}", "index": i, "text": p} for i, p in enumerate(raw_paras)]


def resolve_character_aliases(
    novel_text: str,
    character_registry: dict[str, dict[str, Any]],
    alias_bindings: dict[str, str],
) -> dict[str, Any]:
    """Bind character names/aliases in novel to registered character asset IDs.

    Returns resolved bindings and any ambiguous/unmatched aliases for a single upfront user confirmation.
    """
    resolved: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    unmatched: list[str] = []

    # Check known aliases first
    for alias, cid in alias_bindings.items():
        if alias in novel_text:
            if cid in character_registry:
                resolved[alias] = cid
            else:
                unmatched.append(alias)

    # Auto-match registered character display names / aliases
    for cid, meta in character_registry.items():
        names = [meta.get("name", "")] + list(meta.get("aliases", []))
        for name in [n for n in names if n]:
            if name in novel_text:
                if name in resolved and resolved[name] != cid:
                    ambiguous.setdefault(name, [resolved[name]]).append(cid)
                else:
                    resolved[name] = cid

    return {
        "resolved": resolved,
        "ambiguous": ambiguous,
        "unmatched": sorted(set(unmatched)),
        "needs_user_confirmation": bool(ambiguous or unmatched),
    }


def validate_storyboard_bundle(
    novel_text: str,
    story: dict[str, Any],
    script: dict[str, Any],
    scenes: dict[str, Any],
    shots: dict[str, Any],
) -> dict[str, Any]:
    """Validate schema compliance and end-to-end novel -> script -> shots traceability."""
    errors: list[str] = []
    paragraphs = split_novel_paragraphs(novel_text)
    valid_pids = {p["paragraph_id"] for p in paragraphs}

    for name, doc in (("story", story), ("script", script), ("scenes", scenes), ("shots", shots)):
        if not isinstance(doc, dict):
            errors.append(f"{name}.json must be a JSON object")
            continue
        if not doc.get("schema_version"):
            errors.append(f"{name}.json missing schema_version")

    scene_ids = {s.get("scene_id") for s in scenes.get("scenes", []) if isinstance(s, dict)}
    if not scene_ids:
        errors.append("scenes.json must define at least one scene")

    shot_list = shots.get("shots", [])
    if not shot_list:
        errors.append("shots.json must define at least one shot")

    covered_pids: set[str] = set()
    dialogue_lines_in_shots: list[str] = []

    for idx, sh in enumerate(shot_list):
        if not isinstance(sh, dict):
            errors.append(f"Shot at index {idx} must be a JSON object")
            continue
        sid = sh.get("shot_id", f"index_{idx}")
        for field in REQUIRED_SHOT_FIELDS:
            if field not in sh:
                errors.append(f"Shot {sid} missing required field '{field}'")
        if sh.get("scene_id") not in scene_ids:
            errors.append(f"Shot {sid} references unknown scene_id {sh.get('scene_id')!r}")
        dur = sh.get("duration_sec", 0)
        if not isinstance(dur, (int, float)) or dur <= 0:
            errors.append(f"Shot {sid} has invalid duration_sec={dur!r}")
        src_pids = sh.get("source_paragraphs", [])
        if isinstance(src_pids, str):
            src_pids = [src_pids]
        for pid in src_pids:
            if pid not in valid_pids:
                errors.append(f"Shot {sid} references unknown paragraph_id {pid!r}")
            else:
                covered_pids.add(pid)
        dlg = sh.get("dialogue")
        if isinstance(dlg, dict) and dlg.get("text"):
            if not dlg.get("speaker_id"):
                errors.append(f"Shot {sid} has dialogue text but missing speaker_id")
            dialogue_lines_in_shots.append(str(dlg["text"]))
        elif isinstance(dlg, str) and dlg.strip():
            errors.append(f"Shot {sid} dialogue must be an object {{speaker_id, text}}")

    uncovered = sorted(valid_pids - covered_pids)
    if uncovered:
        errors.append(f"Novel paragraphs not traced to any shot: {uncovered}")

    # Check quoted dialogue in novel appears in shots (ignore minor punctuation differences)
    quoted_in_novel = re.findall(r"“([^”]+)”|\"([^\"]+)\"", novel_text)
    norm_dlgs = [re.sub(r"[，。！？、,.!?\s]+", "", d) for d in dialogue_lines_in_shots]
    for pair in quoted_in_novel:
        quote = pair[0] or pair[1]
        norm_q = re.sub(r"[，。！？、,.!?\s]+", "", quote)
        if norm_q and not any(norm_q in nd for nd in norm_dlgs):
            errors.append(f"Important novel dialogue not traced to any shot: {quote!r}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "paragraph_count": len(paragraphs),
        "covered_paragraphs": sorted(covered_pids),
        "shot_count": len(shot_list),
        "scene_count": len(scene_ids),
    }


def estimate_chinese_speech_duration(text: str, *, chars_per_sec: float = 4.2, pad_sec: float = 0.6) -> float:
    """Estimate provisional Chinese dialogue duration before actual TTS generation."""
    clean = re.sub(r"[\s，。！？、“”\"'：；（）()—…\-]", "", text or "")
    if not clean:
        return 0.0
    return round(max(1.2, len(clean) / chars_per_sec + pad_sec), 2)


def revise_shot_durations_from_audio(
    shots_doc: dict[str, Any],
    measured_audio_durations: dict[str, float],
    *,
    min_shot_sec: float = 2.0,
    max_shot_sec: float = 6.0,
    pad_sec: float = 0.6,
) -> dict[str, Any]:
    """Revise shot durations after real TTS audio generation, keeping natural pacing and avoiding uniform lengths."""
    import copy

    updated = copy.deepcopy(shots_doc)
    for shot in updated.get("shots", []):
        sid = shot["shot_id"]
        if sid in measured_audio_durations and measured_audio_durations[sid] > 0:
            audio_sec = measured_audio_durations[sid]
            target_sec = max(min_shot_sec, min(max_shot_sec, round(audio_sec + pad_sec, 2)))
            shot["audio_duration_sec"] = round(audio_sec, 3)
            shot["duration_sec"] = max(float(shot.get("duration_sec", min_shot_sec)), target_sec)
    return updated


class NovelDirector:
    """Orchestrates DeepSeek (default) / OpenAI-compatible novel->storyboard planning with JSON validation & repair."""

    def __init__(
        self,
        llm_client: Optional[DirectorLLMClient] = None,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.llm = llm_client or DirectorLLMClient(provider=provider, model=model)
        self.m3 = self.llm  # backward-compatible attribute alias

    def plan_with_llm(
        self,
        novel_text: str,
        character_profiles: dict[str, dict[str, Any]],
        project_dir: Path,
        *,
        max_repair_retries: int = 2,
    ) -> dict[str, Any]:
        """Generate story/script/scenes/shots/continuity via configured Director LLM (DeepSeek default)."""
        out_dir = ensure_within_project(project_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paragraphs = split_novel_paragraphs(novel_text)

        char_summary = {
            cid: {
                "name": p.get("name"),
                "trigger_word": p.get("trigger_word"),
                "identity": p.get("fixed_identity"),
                "default_wardrobe": p.get("default_wardrobe"),
            }
            for cid, p in character_profiles.items()
        }

        system_prompt = (
            "你是一位电影级写实短片导演、摄影指导与连续性总监（适配 RealVisXL V5.0 关键帧 + Wan2.2-TI2V-5B 微动作视频模型）。"
            "仅输出严格合法的 JSON 对象，不输出 Markdown 围栏或多余解释。"
            "所有镜头必须忠实还原原文人物、因果、对白、道具与左右手持物状态，确保可追溯。"
            "【抗人脸畸变构图铁律】由于 5B 视频模型在 480p 下对远景小脸的大幅度转头/快步走极易变形，必须优先安排中近景（medium close-up / close-up，人物面部占画面高度≥30%）承载表情与对白；"
            "每个镜头只承载一个缓慢平稳的微动作（如轻抬杯、微点头、缓推镜头），严禁让远景或双人全景里的小脸做大幅快速转头或疾步走动；远景/走动镜头控制在 2 秒左右且以缓推拉、侧影或背影切镜为主。"
            "必须保持同场景一致的空间与色温，并为每个场景提供 scene_anchor_prompt（无人空镜母图英文描述）以锁定房间/街道风格。"
        )

        # Step 1: story.json
        story_resp = self.llm.chat_json(
            system_prompt,
            json.dumps(
                {
                    "task": "generate_story_json",
                    "schema_version": SCHEMA_VERSION,
                    "paragraphs": paragraphs,
                    "characters": char_summary,
                    "required_keys": ["schema_version", "title", "synopsis", "characters", "props", "events", "paragraphs"],
                },
                ensure_ascii=False,
            ),
        )
        story = story_resp["data"]
        if isinstance(story, list):
            story = {"events": story}
        elif not isinstance(story, dict):
            story = {"synopsis": str(story)}
        story.setdefault("schema_version", SCHEMA_VERSION)
        story["source"] = {"engine": story_resp["provider"], "model": story_resp["model_returned"]}

        # Step 2: script.json + scenes.json (with scene_anchor_prompt for IP-Adapter style transfer consistency)
        script_resp = self.llm.chat_json(
            system_prompt,
            json.dumps(
                {
                    "task": "generate_script_and_scenes",
                    "schema_version": SCHEMA_VERSION,
                    "story": story,
                    "required_keys": ["script", "scenes"],
                    "output_format_hint": {
                        "script": {"schema_version": SCHEMA_VERSION, "lines": []},
                        "scenes": {"schema_version": SCHEMA_VERSION, "scenes": []},
                    },
                    "scene_fields": [
                        "scene_id", "scene_asset_id", "location", "time_of_day",
                        "weather", "lighting", "description", "scene_anchor_prompt"
                    ],
                },
                ensure_ascii=False,
            ),
        )
        raw_step2 = script_resp["data"] if isinstance(script_resp["data"], dict) else {}
        raw_script = raw_step2.get("script", {})
        if isinstance(raw_script, list):
            script = {"lines": raw_script}
        elif isinstance(raw_script, dict):
            script = raw_script
        else:
            script = {"content": raw_script}

        raw_scenes = raw_step2.get("scenes", {})
        if isinstance(raw_scenes, list):
            scenes = {"scenes": raw_scenes}
        elif isinstance(raw_scenes, dict):
            scenes = raw_scenes
            if "scenes" not in scenes and "scene_id" in scenes:
                scenes = {"scenes": [scenes]}
        else:
            scenes = {"scenes": []}
        script.setdefault("schema_version", SCHEMA_VERSION)
        scenes.setdefault("schema_version", SCHEMA_VERSION)

        # Step 3: shots.json with bounded validation & repair retry loop
        shots_prompt = {
            "task": "generate_shots_json",
            "schema_version": SCHEMA_VERSION,
            "paragraphs": paragraphs,
            "characters": char_summary,
            "script": script,
            "scenes": scenes,
            "required_shot_fields": list(REQUIRED_SHOT_FIELDS),
            "output_format_hint": {"schema_version": SCHEMA_VERSION, "shots": []},
            "rules": [
                "每个短镜头只承载一个自然微动作（3-4秒），避免手部或小道具形变",
                "使用正反打、反应镜头、空镜、动作匹配剪辑；同机位连续动作设置 reference_frames.reuse_prev_tail=true",
                "严格遵守 180 度轴线：双人戏保持同一人物在画面固定左/右侧，避免左右翻转",
                "精确记录每个道具的归属和左右手位置（table/left_hand/right_hand/left_pocket）",
                "正提示词用英文电影抓拍风格（candid 35mm film still, shot on ARRI Alexa, off-camera natural gaze），禁止写看镜头摆拍；并包含对应角色触发词与完整服装描述",
                "所有原文对白必须逐字出现在对应镜头的 dialogue.text 中，并填好 dialogue.speaker_id（必须是已知角色 ID）",
            ],
        }
        shots: dict[str, Any] = {}
        validation: dict[str, Any] = {}
        default_scene_id = (
            scenes["scenes"][0].get("scene_id", "SC01")
            if isinstance(scenes.get("scenes"), list) and scenes["scenes"] and isinstance(scenes["scenes"][0], dict)
            else "SC01"
        )
        for attempt in range(max_repair_retries + 1):
            resp = self.llm.chat_json(system_prompt, json.dumps(shots_prompt, ensure_ascii=False), max_tokens=6144)
            raw_shots = resp["data"]
            if isinstance(raw_shots, list):
                shots = {"shots": raw_shots}
            elif isinstance(raw_shots, dict):
                shots = raw_shots
                if "shots" not in shots:
                    for alt_k in ("shot_list", "storyboard", "items"):
                        if isinstance(shots.get(alt_k), list):
                            shots["shots"] = shots[alt_k]
                            break
            else:
                shots = {"shots": []}
            shots.setdefault("schema_version", SCHEMA_VERSION)
            shots["source"] = {"engine": resp["provider"], "model": resp["model_returned"], "attempt": attempt + 1}

            # Fill safe structural defaults & normalize LLM string/list coercions
            known_cids = list(char_summary.keys())
            for s_idx, sh in enumerate(shots.get("shots", [])):
                if not isinstance(sh, dict):
                    continue
                sh.setdefault("shot_id", f"S{s_idx + 1:02d}")
                sh.setdefault("scene_id", default_scene_id)
                sh.setdefault("scene_asset_id", sh.get("scene_id", default_scene_id))
                spids = sh.get("source_paragraphs")
                if isinstance(spids, str):
                    sh["source_paragraphs"] = [spids]
                elif not isinstance(spids, list) or not spids:
                    sh["source_paragraphs"] = [paragraphs[min(s_idx, len(paragraphs) - 1)]["paragraph_id"]] if paragraphs else ["P01"]
                cids_raw = sh.get("character_ids")
                if isinstance(cids_raw, str):
                    sh["character_ids"] = [cids_raw] if cids_raw.strip() else []
                elif not isinstance(cids_raw, list):
                    sh["character_ids"] = []
                sh.setdefault("shot_type", "medium_close_up")
                sh.setdefault("camera_movement", "steady slow push-in")
                try:
                    sh["duration_sec"] = float(sh.get("duration_sec", 3.5))
                except Exception:
                    sh["duration_sec"] = 3.5
                beats_raw = sh.get("action_beats")
                if isinstance(beats_raw, str):
                    sh["action_beats"] = [beats_raw]
                elif not isinstance(beats_raw, list) or not beats_raw:
                    sh["action_beats"] = [str(sh.get("description", "subtle natural motion"))]
                # Normalize dialogue if LLM emitted plain string or list
                dlg_raw = sh.get("dialogue")
                if isinstance(dlg_raw, str):
                    txt = dlg_raw.strip()
                    if txt and txt.lower() not in ("none", "null", "无", "无对白", "n/a"):
                        spk_guess = sh["character_ids"][0] if sh["character_ids"] else (known_cids[0] if known_cids else "")
                        sh["dialogue"] = {"speaker_id": spk_guess, "text": txt}
                    else:
                        sh["dialogue"] = None
                elif isinstance(dlg_raw, list):
                    first_d = next((x for x in dlg_raw if isinstance(x, dict) and x.get("text")), None)
                    sh["dialogue"] = first_d
                elif not isinstance(dlg_raw, dict):
                    sh["dialogue"] = None
                # Normalize dict-typed state fields if LLM emitted plain strings
                for dict_field in ("start_state", "end_state", "reference_frames", "prop_ownership"):
                    val = sh.get(dict_field)
                    if not isinstance(val, dict):
                        sh[dict_field] = {"note": str(val)} if val else {}
                tr_val = sh.get("transition")
                if isinstance(tr_val, str):
                    sh["transition"] = {"type": tr_val}
                elif not isinstance(tr_val, dict):
                    sh["transition"] = {"type": "continuous"}
                sh.setdefault("positive_prompt", str(sh.get("prompt", "candid 35mm film still, shot on ARRI Alexa, natural lighting")))
                sh.setdefault("negative_prompt", "cartoon, anime, 3d render, cgi, distorted face, extra fingers, watermark, text")
                sh.setdefault("seed", 100100 + s_idx * 37)

            validation = validate_storyboard_bundle(novel_text, story, script, scenes, shots)
            if validation["ok"]:
                break
            shots_prompt = {
                "task": "repair_shots_json",
                "previous_shots": shots,
                "validation_errors": validation["errors"],
                "paragraphs": paragraphs,
                "characters": char_summary,
                "scenes": scenes,
            }

        if not validation.get("ok"):
            raise StoryboardValidationError(f"Director LLM shots failed validation after retries: {validation.get('errors')}")

        repaired_shots, continuity = repair_continuity_conflicts(shots, scenes, max_rounds=2)

        return save_storyboard_bundle(out_dir, story, script, scenes, repaired_shots, continuity)

    # Backward-compatible alias
    plan_with_minimax_m3 = plan_with_llm


def save_storyboard_bundle(
    project_dir: Path,
    story: dict[str, Any],
    script: dict[str, Any],
    scenes: dict[str, Any],
    shots: dict[str, Any],
    continuity: dict[str, Any],
) -> dict[str, str]:
    out_dir = ensure_within_project(project_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "story": str(atomic_write_json(out_dir / "story.json", story)),
        "script": str(atomic_write_json(out_dir / "script.json", script)),
        "scenes": str(atomic_write_json(out_dir / "scenes.json", scenes)),
        "shots": str(atomic_write_json(out_dir / "shots.json", shots)),
        "continuity": str(atomic_write_json(out_dir / "continuity.json", continuity)),
    }
    return paths
