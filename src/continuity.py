"""Cross-shot continuity state engine: planned vs observed state, conflict detection, and bounded repair."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ContinuityConflict:
    shot_id: str
    prev_shot_id: Optional[str]
    dimension: str
    severity: str  # "critical" | "warning"
    expected: Any
    actual: Any
    prop_or_char: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "prev_shot_id": self.prev_shot_id,
            "dimension": self.dimension,
            "severity": self.severity,
            "expected": self.expected,
            "actual": self.actual,
            "prop_or_char": self.prop_or_char,
            "message": self.message,
        }


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def validate_continuity(shots_doc: dict[str, Any], scenes_doc: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Validate planned state transitions across shots and detect causal/prop/hand/wardrobe/location conflicts."""
    shots = shots_doc.get("shots", [])
    conflicts: list[ContinuityConflict] = []
    timeline_records: list[dict[str, Any]] = []
    prev_shot: Optional[dict[str, Any]] = None
    prev_end: dict[str, Any] = {}

    for shot in shots:
        if not isinstance(shot, dict):
            continue
        sid = shot["shot_id"]
        start_state = _as_dict(shot.get("start_state"))
        end_state = _as_dict(shot.get("end_state"))
        transition = _as_dict(shot.get("transition"))
        trans_type = transition.get("type", "continuous")
        has_narrative_jump = trans_type in ("scene_change", "time_jump", "cut_scene")

        if prev_shot is not None:
            prev_sid = prev_shot["shot_id"]

            # 1. Location / time_of_day / weather continuity
            for env_dim in ("location", "time_of_day", "weather"):
                p_val = prev_end.get(env_dim)
                c_val = start_state.get(env_dim)
                if p_val and c_val and p_val != c_val and not has_narrative_jump:
                    conflicts.append(
                        ContinuityConflict(
                            shot_id=sid,
                            prev_shot_id=prev_sid,
                            dimension=env_dim,
                            severity="critical",
                            expected=p_val,
                            actual=c_val,
                            prop_or_char="scene",
                            message=f"Shot {sid} changes {env_dim} from {p_val!r} to {c_val!r} without narrative transition.",
                        )
                    )

            # 2. Wardrobe continuity per character
            prev_chars = _as_dict(prev_end.get("characters"))
            curr_chars = _as_dict(start_state.get("characters"))
            for cid, cinfo in curr_chars.items():
                if cid in prev_chars and isinstance(prev_chars[cid], dict) and isinstance(cinfo, dict):
                    p_wardrobe = prev_chars[cid].get("wardrobe")
                    c_wardrobe = cinfo.get("wardrobe")
                    if p_wardrobe and c_wardrobe and p_wardrobe != c_wardrobe and trans_type != "time_jump":
                        conflicts.append(
                            ContinuityConflict(
                                shot_id=sid,
                                prev_shot_id=prev_sid,
                                dimension="wardrobe",
                                severity="critical",
                                expected=p_wardrobe,
                                actual=c_wardrobe,
                                prop_or_char=cid,
                                message=f"Character {cid} wardrobe changed unexpectedly from {p_wardrobe!r} to {c_wardrobe!r}.",
                            )
                        )
                    # Held hand continuity per character
                    p_hand = prev_chars[cid].get("held_hand")
                    c_hand = cinfo.get("held_hand")
                    p_item = prev_chars[cid].get("holding_prop")
                    c_item = cinfo.get("holding_prop")
                    if p_item and c_item == p_item and p_hand != c_hand:
                        conflicts.append(
                            ContinuityConflict(
                                shot_id=sid,
                                prev_shot_id=prev_sid,
                                dimension="held_hand",
                                severity="critical",
                                expected=p_hand,
                                actual=c_hand,
                                prop_or_char=f"{cid}:{p_item}",
                                message=(
                                    f"Held-hand conflict on {cid} holding {p_item!r}: "
                                    f"prev shot {prev_sid} ended with {p_hand!r}, but {sid} starts with {c_hand!r}."
                                ),
                            )
                        )

            # 3. Prop location & ownership continuity
            prev_props = _as_dict(prev_end.get("props"))
            curr_props = _as_dict(start_state.get("props"))
            for pid, cprop in curr_props.items():
                if pid in prev_props and isinstance(prev_props[pid], dict) and isinstance(cprop, dict):
                    pprop = prev_props[pid]
                    if pprop.get("holder_id") != cprop.get("holder_id") or pprop.get("location") != cprop.get("location"):
                        if not has_narrative_jump or (
                            pprop.get("location") != cprop.get("location")
                            and cprop.get("location") in ("left_hand", "right_hand")
                            and pprop.get("location") in ("left_hand", "right_hand")
                        ):
                            conflicts.append(
                                ContinuityConflict(
                                    shot_id=sid,
                                    prev_shot_id=prev_sid,
                                    dimension="prop_location",
                                    severity="critical",
                                    expected={"holder_id": pprop.get("holder_id"), "location": pprop.get("location")},
                                    actual={"holder_id": cprop.get("holder_id"), "location": cprop.get("location")},
                                    prop_or_char=pid,
                                    message=(
                                        f"Prop {pid!r} teleported/switched hands between {prev_sid} "
                                        f"({pprop.get('holder_id')}/{pprop.get('location')}) and {sid} "
                                        f"({cprop.get('holder_id')}/{cprop.get('location')})."
                                    ),
                                )
                            )

        # 4. Internal consistency between shot's start_state and prop_ownership / prompt mentions
        start_props = _as_dict(start_state.get("props"))
        shot_ownership = _as_dict(shot.get("prop_ownership"))
        for pid, own in shot_ownership.items():
            if pid in start_props and isinstance(own, dict) and isinstance(start_props[pid], dict):
                sp = start_props[pid]
                if own.get("initial_hand") and sp.get("location") in ("left_hand", "right_hand"):
                    if own["initial_hand"] != sp["location"]:
                        conflicts.append(
                            ContinuityConflict(
                                shot_id=sid,
                                prev_shot_id=prev_shot["shot_id"] if prev_shot else None,
                                dimension="held_hand",
                                severity="critical",
                                expected=sp["location"],
                                actual=own["initial_hand"],
                                prop_or_char=pid,
                                message=(
                                    f"Shot {sid} prop_ownership.initial_hand={own['initial_hand']!r} "
                                    f"conflicts with start_state location={sp['location']!r} for {pid!r}."
                                ),
                            )
                        )

        timeline_records.append(
            {
                "shot_id": sid,
                "scene_id": shot.get("scene_id"),
                "planned_start_state": copy.deepcopy(start_state),
                "planned_end_state": copy.deepcopy(end_state),
                "observed_state": shot.get("observed_state"),
                "qa_status": shot.get("qa_status", "pending"),
                "confirmed": False,
            }
        )
        prev_shot = shot
        prev_end = end_state

    return {
        "schema_version": "1.0.0",
        "ok": len([c for c in conflicts if c.severity == "critical"]) == 0,
        "conflict_count": len(conflicts),
        "conflicts": [c.to_dict() for c in conflicts],
        "shots_continuity": timeline_records,
        "repair_history": [],
    }


def _swap_hand_in_text(text: str, wrong_hand: str, correct_hand: str) -> str:
    if not text or wrong_hand == correct_hand:
        return text
    mapping = {
        ("left_hand", "right_hand"): [
            (r"\bleft hand\b", "right hand"),
            (r"左手", "右手"),
        ],
        ("right_hand", "left_hand"): [
            (r"\bright hand\b", "left hand"),
            (r"右手", "左手"),
        ],
    }
    out = text
    for pat, repl in mapping.get((wrong_hand, correct_hand), []):
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out


def repair_continuity_conflicts(
    shots_doc: dict[str, Any],
    scenes_doc: Optional[dict[str, Any]] = None,
    *,
    max_rounds: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically repair detected continuity conflicts (bounded retries) and re-validate."""
    repaired = copy.deepcopy(shots_doc)
    shots_by_id = {s["shot_id"]: s for s in repaired.get("shots", [])}
    repair_history: list[dict[str, Any]] = []

    for round_idx in range(1, max_rounds + 1):
        report = validate_continuity(repaired, scenes_doc)
        if report["ok"]:
            report["repair_history"] = repair_history
            return repaired, report

        fixes_this_round = 0
        for conflict in report["conflicts"]:
            if conflict["severity"] != "critical":
                continue
            sid = conflict["shot_id"]
            shot = shots_by_id.get(sid)
            if not shot:
                continue
            dim = conflict["dimension"]

            if dim == "held_hand":
                expected_hand = conflict["expected"]
                actual_hand = conflict["actual"]
                target = conflict["prop_or_char"]
                if ":" in target:
                    cid, pid = target.split(":", 1)
                    if cid in shot.get("start_state", {}).get("characters", {}):
                        shot["start_state"]["characters"][cid]["held_hand"] = expected_hand
                    if pid in shot.get("start_state", {}).get("props", {}):
                        if shot["start_state"]["props"][pid].get("location") in ("left_hand", "right_hand"):
                            shot["start_state"]["props"][pid]["location"] = expected_hand
                    if pid in shot.get("prop_ownership", {}):
                        shot["prop_ownership"][pid]["initial_hand"] = expected_hand
                else:
                    pid = target
                    if pid in shot.get("prop_ownership", {}):
                        shot["prop_ownership"][pid]["initial_hand"] = expected_hand
                # Also align prompt & action beats text
                if isinstance(actual_hand, str) and isinstance(expected_hand, str):
                    shot["positive_prompt"] = _swap_hand_in_text(
                        shot.get("positive_prompt", ""), actual_hand, expected_hand
                    )
                    shot["action_beats"] = [
                        _swap_hand_in_text(b, actual_hand, expected_hand)
                        for b in shot.get("action_beats", [])
                    ]
                fixes_this_round += 1
                repair_history.append(
                    {
                        "round": round_idx,
                        "shot_id": sid,
                        "dimension": dim,
                        "prop_or_char": target,
                        "old_value": actual_hand,
                        "new_value": expected_hand,
                        "action": "aligned_held_hand_state_and_prompt",
                    }
                )

            elif dim == "prop_location":
                pid = conflict["prop_or_char"]
                exp = conflict["expected"]
                act = conflict["actual"]
                if pid in shot.get("start_state", {}).get("props", {}):
                    shot["start_state"]["props"][pid]["holder_id"] = exp["holder_id"]
                    shot["start_state"]["props"][pid]["location"] = exp["location"]
                if pid in shot.get("prop_ownership", {}):
                    shot["prop_ownership"][pid]["initial_holder_id"] = exp["holder_id"]
                    if exp["location"] in ("left_hand", "right_hand"):
                        shot["prop_ownership"][pid]["initial_hand"] = exp["location"]
                if (
                    isinstance(act.get("location"), str)
                    and isinstance(exp.get("location"), str)
                    and act["location"] in ("left_hand", "right_hand")
                    and exp["location"] in ("left_hand", "right_hand")
                ):
                    shot["positive_prompt"] = _swap_hand_in_text(
                        shot.get("positive_prompt", ""), act["location"], exp["location"]
                    )
                fixes_this_round += 1
                repair_history.append(
                    {
                        "round": round_idx,
                        "shot_id": sid,
                        "dimension": dim,
                        "prop_or_char": pid,
                        "old_value": act,
                        "new_value": exp,
                        "action": "aligned_prop_location_to_prev_end_state",
                    }
                )

            elif dim == "wardrobe":
                cid = conflict["prop_or_char"]
                exp = conflict["expected"]
                if cid in shot.get("start_state", {}).get("characters", {}):
                    shot["start_state"]["characters"][cid]["wardrobe"] = exp
                    fixes_this_round += 1
                    repair_history.append(
                        {
                            "round": round_idx,
                            "shot_id": sid,
                            "dimension": dim,
                            "prop_or_char": cid,
                            "old_value": conflict["actual"],
                            "new_value": exp,
                            "action": "restored_character_wardrobe",
                        }
                    )

            elif dim in ("location", "time_of_day", "weather"):
                shot.setdefault("start_state", {})[dim] = conflict["expected"]
                fixes_this_round += 1
                repair_history.append(
                    {
                        "round": round_idx,
                        "shot_id": sid,
                        "dimension": dim,
                        "prop_or_char": "scene",
                        "old_value": conflict["actual"],
                        "new_value": conflict["expected"],
                        "action": f"restored_scene_{dim}",
                    }
                )

        if fixes_this_round == 0:
            break

    final_report = validate_continuity(repaired, scenes_doc)
    final_report["repair_history"] = repair_history
    return repaired, final_report


def record_observed_shot_state(
    continuity_doc: dict[str, Any],
    shot_id: str,
    observed_state: dict[str, Any],
    *,
    qa_passed: bool,
    qa_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Update observed_state for a shot. Only passed shots confirm downstream state propagation."""
    updated = copy.deepcopy(continuity_doc)
    for rec in updated.get("shots_continuity", []):
        if rec["shot_id"] == shot_id:
            rec["observed_state"] = observed_state
            rec["qa_status"] = "passed" if qa_passed else "failed_or_needs_review"
            rec["qa_notes"] = qa_notes or []
            rec["confirmed"] = bool(qa_passed)
            break
    return updated
