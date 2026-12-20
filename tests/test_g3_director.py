"""G3 Director, Traceability, Continuity Conflict Detection & Auto-Repair Acceptance Tests."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.continuity import record_observed_shot_state, repair_continuity_conflicts, validate_continuity
from src.director import (
    estimate_chinese_speech_duration,
    resolve_character_aliases,
    revise_shot_durations_from_audio,
    validate_storyboard_bundle,
)
from src.llm_client import DirectorLLMClient, LLMAuthError
from src.minimax_client import MiniMaxAuthError, MiniMaxM3Client

ACCEPTANCE_NOVEL = (
    "傍晚，林岚推开工作室的门。周远坐在窗边，桌上放着一只蓝色杯子。"
    "林岚走到桌边，右手拿起杯子，喝了一口。"
    "周远抬头问：“车票带了吗？”"
    "她把杯子放回桌上，从左侧衣袋里取出车票，笑着说：“这次没忘。”"
    "两人走出工作室。到了楼下，雨刚停，林岚把车票交到周远手中。"
)


def build_acceptance_storyboard_fixture(
    linlan_id: str = "char_linlan",
    zhouyuan_id: str = "char_zhouyuan",
    linlan_trigger: str = "linlan_person",
    zhouyuan_trigger: str = "zhouyuan_person",
) -> tuple[dict, dict, dict, dict]:
    """Structured storyboard matching the fixed acceptance novel (explicitly marked as non-M3 fixture)."""
    provenance = {
        "engine": "manual_structured_fixture",
        "is_minimax_m3": False,
        "note": "Structured fixture used for deterministic G3/G4/G5 testing when MINIMAX_API_KEY is not injected.",
    }
    story = {
        "schema_version": "1.0.0",
        "source": provenance,
        "title": "傍晚工作室与车票",
        "synopsis": ACCEPTANCE_NOVEL,
        "paragraphs": [{"paragraph_id": "P01", "index": 0, "text": ACCEPTANCE_NOVEL}],
        "characters": [
            {"character_id": linlan_id, "name": "林岚", "trigger_word": linlan_trigger},
            {"character_id": zhouyuan_id, "name": "周远", "trigger_word": zhouyuan_trigger},
        ],
        "props": [
            {"prop_id": "blue_cup", "name": "蓝色杯子", "initial_location": "table"},
            {"prop_id": "train_ticket", "name": "车票", "initial_location": "left_pocket", "initial_holder_id": linlan_id},
        ],
    }
    scenes = {
        "schema_version": "1.0.0",
        "source": provenance,
        "scenes": [
            {
                "scene_id": "SC01",
                "scene_asset_id": "scene_studio_dusk",
                "location": "studio_interior",
                "time_of_day": "dusk",
                "weather": "light_rain_outside",
                "lighting": "warm tungsten desk lamp inside, deep cool blue-hour dusk twilight through large rain-streaked window",
                "description": "Warm wood-paneled creative design studio interior at dusk, dark walnut wooden desk beside a large rain-streaked window, warm amber brass desk lamp, moody cinema atmosphere",
                "scene_anchor_prompt": "candid 35mm cinema establishing shot of an empty cozy modern creative studio interior at blue-hour dusk, warm walnut wood desk beside a tall rain-streaked window overlooking dark twilight city, glowing warm amber brass desk lamp casting soft golden pool on the wood desk, muted teal shadows and warm tungsten highlights, shot on ARRI Alexa 35mm lens, subtle film grain, no people",
            },
            {
                "scene_id": "SC02",
                "scene_asset_id": "scene_downstairs_after_rain",
                "location": "building_downstairs_street",
                "time_of_day": "dusk",
                "weather": "rain_just_stopped",
                "lighting": "wet dark asphalt reflecting warm amber streetlamps and deep blue twilight sky",
                "description": "Quiet narrow urban sidewalk outside a red-brick creative studio building entrance downstairs at dusk right after rain stopped, glistening wet pavement",
                "scene_anchor_prompt": "candid 35mm cinema establishing shot outdoors at blue-hour dusk right after rain stopped, quiet urban sidewalk outside a modern dark-brick studio building glass entrance, glistening wet asphalt and puddles reflecting warm amber streetlamps, soft evening mist, muted teal twilight sky and warm golden highlights, shot on ARRI Alexa 35mm lens, subtle film grain, no people",
            },
        ],
    }
    script = {
        "schema_version": "1.0.0",
        "source": provenance,
        "scenes": [
            {
                "scene_id": "SC01",
                "beats": [
                    "林岚傍晚推开工作室的门进入",
                    "周远坐在窗边，桌上放着蓝色杯子",
                    "林岚走到桌边，右手拿起蓝色杯子喝一口",
                    "周远抬头问：车票带了吗？",
                    "林岚把蓝色杯子放回桌上，从左侧衣袋取出车票，笑着说：这次没忘。",
                    "两人一起走出工作室",
                ],
            },
            {
                "scene_id": "SC02",
                "beats": ["楼下雨刚停，湿润路面反光", "林岚把车票交到周远手中"],
            },
        ],
    }

    w_lin = "beige trench coat over white knit sweater, dark trousers"
    w_zhou = "dark navy casual jacket over gray shirt, black trousers"
    neg = "cartoon, anime, 3d render, plastic skin, deformed hands, extra fingers, blurry, watermark, text, low quality"

    def _state(loc, tod, weather, lin_hand, lin_item, cup_holder, cup_loc, tkt_holder, tkt_loc):
        return {
            "location": loc,
            "time_of_day": tod,
            "weather": weather,
            "characters": {
                linlan_id: {
                    "wardrobe": w_lin,
                    "held_hand": lin_hand,
                    "holding_prop": lin_item,
                },
                zhouyuan_id: {
                    "wardrobe": w_zhou,
                    "held_hand": "right_hand" if tkt_holder == zhouyuan_id else "none",
                    "holding_prop": "train_ticket" if tkt_holder == zhouyuan_id else None,
                },
            },
            "props": {
                "blue_cup": {"holder_id": cup_holder, "location": cup_loc},
                "train_ticket": {"holder_id": tkt_holder, "location": tkt_loc},
            },
        }

    shots = {
        "schema_version": "1.0.0",
        "source": provenance,
        "shots": [
            {
                "scene_id": "SC01",
                "shot_id": "S01",
                "duration_sec": 3.5,
                "character_ids": [linlan_id],
                "action_beats": ["林岚推开工作室木门走进室内，自然环顾室内"],
                "expression": "calm, slight warm smile",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "medium_wide",
                "camera_angle": "eye_level",
                "focal_length_intent": "35mm cinematic",
                "camera_movement": "subtle slow push in",
                "blocking_and_eyeline": "Lin Lan enters from screen left looking right toward the window desk",
                "lighting": "warm indoor tungsten mixed with blue dusk light",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "transition": {"type": "fade_in", "note": "Opening shot"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, {linlan_trigger}, young Chinese woman in {w_lin}, side-angle medium wide shot pushing open a walnut wooden studio door and stepping inside from left, looking naturally toward screen right off-camera, warm amber tungsten desk lamp glow mixed with cool blue dusk window light, natural skin pores, subtle film grain",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id]},
                "seed": 100101,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S02",
                "duration_sec": 3.5,
                "character_ids": [zhouyuan_id],
                "action_beats": ["周远安静坐在窗边木桌旁，桌上清晰放着一只蓝色陶瓷杯"],
                "expression": "relaxed, attentive",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "medium",
                "camera_angle": "eye_level",
                "focal_length_intent": "50mm cinematic",
                "camera_movement": "static with gentle breathing motion",
                "blocking_and_eyeline": "Zhou Yuan seated right of frame near window, looking left toward door; blue ceramic cup clearly on wooden desk",
                "lighting": "cool twilight dusk from window, warm desk lamp key light",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {"blue_cup": {"initial_holder_id": None, "location": "table"}},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "transition": {"type": "cut", "note": "Eyeline match from S01"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, medium shot of {zhouyuan_trigger}, young Chinese man in {w_zhou}, seated on the right side of frame at a warm walnut wooden desk beside a dark blue-hour rain-streaked studio window, a distinct cobalt blue ceramic mug resting clearly on the wooden desk in the lower foreground, warm amber desk lamp glow, looking casually toward screen left off-camera, natural film grain",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [zhouyuan_id]},
                "seed": 100202,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S03",
                "duration_sec": 4.0,
                "character_ids": [linlan_id],
                "action_beats": ["林岚走到木桌边，用右手拿起桌上的蓝色杯子，端到唇边喝了一口"],
                "expression": "natural, relaxed",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "medium_close_up",
                "camera_angle": "eye_level",
                "focal_length_intent": "50mm cinematic",
                "camera_movement": "gentle follow as she lifts cup",
                "blocking_and_eyeline": "Lin Lan stands at wooden desk facing right, picking up the blue ceramic cup with her right hand and taking a sip",
                "lighting": "warm desk lamp illuminating face and blue ceramic cup",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {"blue_cup": {"initial_holder_id": None, "initial_hand": "right_hand", "end_hand": "right_hand"}},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "right_hand", "blue_cup", linlan_id, "right_hand", linlan_id, "left_pocket"),
                "transition": {"type": "cut", "note": "Action shot"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, medium close-up of {linlan_trigger}, young Chinese woman in {w_lin} standing beside the warm walnut wooden desk in a dim dusk studio, naturally lifting a cobalt blue ceramic mug in her right hand to take a relaxed sip, looking off-camera right, warm amber brass desk lamp and blue-hour rain-streaked window bokeh behind her, natural skin texture, realistic right hand",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id]},
                "seed": 100303,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S04",
                "duration_sec": 3.5,
                "character_ids": [zhouyuan_id],
                "action_beats": ["周远从窗边抬头看向林岚，自然开口询问"],
                "expression": "curious, gentle concern",
                "dialogue": {"speaker_id": zhouyuan_id, "text": "车票带了吗？", "type": "dialogue"},
                "visible_speaker": True,
                "shot_size": "close_up",
                "camera_angle": "slightly_low",
                "focal_length_intent": "85mm portrait",
                "camera_movement": "steady camera",
                "blocking_and_eyeline": "Zhou Yuan seated on right looking up and left toward Lin Lan (180-degree axis preserved)",
                "lighting": "warm key light with cool window rim light",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "right_hand", "blue_cup", linlan_id, "right_hand", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "right_hand", "blue_cup", linlan_id, "right_hand", linlan_id, "left_pocket"),
                "transition": {"type": "cut", "note": "Reverse angle shot"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, close-up portrait of {zhouyuan_trigger}, young Chinese man in {w_zhou}, seated in the dim warm-wood dusk studio beside a dark blue-hour rain-streaked window, looking up naturally toward screen left with gentle conversational expression, warm amber desk lamp key light and cool twilight rim light, 85mm cinema lens, realistic skin pores, subtle film grain",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [zhouyuan_id]},
                "seed": 100404,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S05",
                "duration_sec": 4.0,
                "character_ids": [linlan_id],
                "action_beats": ["林岚用右手把蓝色杯子稳稳放回木桌上"],
                "expression": "calm, attentive",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "medium_close_up",
                "camera_angle": "eye_level",
                "focal_length_intent": "50mm cinematic",
                "camera_movement": "slight tilt down toward desk",
                "blocking_and_eyeline": "Lin Lan sets the blue ceramic cup down onto the wooden desk with her right hand",
                "lighting": "warm desk lamp",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {"blue_cup": {"initial_holder_id": linlan_id, "initial_hand": "right_hand", "end_location": "table"}},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "right_hand", "blue_cup", linlan_id, "right_hand", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "transition": {"type": "cut", "note": "Action match continuing from S03/S04"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, medium close-up of {linlan_trigger}, young Chinese woman in {w_lin} in the same dim warm-wood dusk studio gently lowering the cobalt blue ceramic mug with her right hand back down onto the walnut wooden desk, warm amber desk lamp glow, steady camera, natural candid motion",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": True, "reuse_tail_from_shot_id": "S03", "character_refs": [linlan_id]},
                "seed": 100505,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S06",
                "duration_sec": 4.0,
                "character_ids": [linlan_id],
                "action_beats": ["林岚从左侧风衣衣袋里取出纸质车票，抬眼微笑说：这次没忘。"],
                "expression": "bright warm smile",
                "dialogue": {"speaker_id": linlan_id, "text": "这次没忘。", "type": "dialogue"},
                "visible_speaker": True,
                "shot_size": "medium_close_up",
                "camera_angle": "eye_level",
                "focal_length_intent": "85mm portrait",
                "camera_movement": "steady camera",
                "blocking_and_eyeline": "Lin Lan faces screen right toward Zhou Yuan, taking a paper train ticket out of her left coat pocket and smiling as she speaks",
                "lighting": "warm soft key light on face and ticket",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {"train_ticket": {"initial_holder_id": linlan_id, "initial_location": "left_pocket", "end_hand": "left_hand"}},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "none", None, None, "table", linlan_id, "left_pocket"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "transition": {"type": "cut", "note": "Continuous dialogue beat"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, medium close-up of {linlan_trigger}, young Chinese woman in {w_lin} in the dim warm-wood dusk studio by the walnut desk and amber lamp, smiling warmly off-camera toward screen right while holding a small rectangular printed railway ticket in her fingers, dark blue-hour window behind her, 85mm cinema lens, realistic skin texture",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id]},
                "seed": 100606,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC01",
                "shot_id": "S07",
                "duration_sec": 3.5,
                "character_ids": [linlan_id, zhouyuan_id],
                "action_beats": ["林岚与周远并肩走向工作室门口并走出工作室"],
                "expression": "relaxed companionship",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "wide",
                "camera_angle": "eye_level",
                "focal_length_intent": "35mm cinematic",
                "camera_movement": "gentle pan following them to the door",
                "blocking_and_eyeline": "Lin Lan on left holding train ticket in left hand, Zhou Yuan on right, walking together out the studio door; blue cup stays on wooden desk",
                "lighting": "warm indoor glow toward open hallway",
                "scene_asset_id": "scene_studio_dusk",
                "prop_ownership": {"blue_cup": {"location": "table"}, "train_ticket": {"holder_id": linlan_id, "location": "left_hand"}},
                "start_state": _state("studio_interior", "dusk", "light_rain_outside", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "end_state": _state("studio_interior", "dusk", "light_rain_outside", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "transition": {"type": "cut", "note": "Exit studio"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, wide two-shot in the dim warm-wood dusk studio, on the left {linlan_trigger} young Chinese woman wearing beige trench coat and black pants, on the right {zhouyuan_trigger} young Chinese man wearing dark navy zip jacket over gray shirt and black pants, walking together naturally toward the open wooden studio doorway, warm amber lamp light, 35mm cinema lens",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id, zhouyuan_id]},
                "seed": 100707,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC02",
                "shot_id": "S08",
                "duration_sec": 3.5,
                "character_ids": [linlan_id, zhouyuan_id],
                "action_beats": ["楼下街边雨刚停，湿润地面映着暖色路灯，两人并肩停下"],
                "expression": "calm evening mood",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "wide",
                "camera_angle": "eye_level",
                "focal_length_intent": "35mm cinematic",
                "camera_movement": "slow establishing push in",
                "blocking_and_eyeline": "Outside studio building downstairs, wet reflective street after rain stopped, Lin Lan on left, Zhou Yuan on right",
                "lighting": "blue hour twilight sky and warm streetlamp reflections on wet pavement",
                "scene_asset_id": "scene_downstairs_after_rain",
                "prop_ownership": {"train_ticket": {"holder_id": linlan_id, "location": "left_hand"}},
                "start_state": _state("building_downstairs_street", "dusk", "rain_just_stopped", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "end_state": _state("building_downstairs_street", "dusk", "rain_just_stopped", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "transition": {"type": "scene_change", "note": "Narrative transition: arrived downstairs after exiting studio"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, full-body wide establishing shot of a young couple (two people standing side by side) outdoors at blue-hour dusk right after rain stopped outside a dark-brick studio glass entrance on a glistening wet sidewalk reflecting warm amber streetlamps, on the left {linlan_trigger} young Chinese woman with long dark hair wearing beige trench coat, on the right {zhouyuan_trigger} young Chinese man with short black hair wearing dark navy jacket and black trousers, natural candid movie framing, subtle film grain",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id, zhouyuan_id]},
                "seed": 100888,
                "source_paragraphs": ["P01"],
            },
            {
                "scene_id": "SC02",
                "shot_id": "S09",
                "duration_sec": 4.5,
                "character_ids": [linlan_id, zhouyuan_id],
                "action_beats": ["雨后微凉的傍晚，林岚伸手将车票自然交到周远手中，周远稳稳接过"],
                "expression": "warm mutual smile",
                "dialogue": {"speaker_id": None, "text": "", "type": "none"},
                "visible_speaker": False,
                "shot_size": "medium_close_up",
                "camera_angle": "eye_level",
                "focal_length_intent": "50mm cinematic",
                "camera_movement": "gentle subtle push in on the ticket handover",
                "blocking_and_eyeline": "Lin Lan on left hands the paper train ticket into Zhou Yuan's right hand on right; wet dusk street bokeh behind",
                "lighting": "warm streetlamp rim light, soft twilight fill",
                "scene_asset_id": "scene_downstairs_after_rain",
                "prop_ownership": {"train_ticket": {"initial_holder_id": linlan_id, "end_holder_id": zhouyuan_id, "end_location": "right_hand"}},
                "start_state": _state("building_downstairs_street", "dusk", "rain_just_stopped", "left_hand", "train_ticket", None, "table", linlan_id, "left_hand"),
                "end_state": _state("building_downstairs_street", "dusk", "rain_just_stopped", "none", None, None, "table", zhouyuan_id, "right_hand"),
                "transition": {"type": "fade_out", "note": "Closing shot"},
                "positive_prompt": f"candid 35mm film still shot on ARRI Alexa, medium two-shot outdoors at blue-hour dusk right after rain outside a glowing brick building entrance on a wet sidewalk, on the left of frame {linlan_trigger} young Chinese woman with long dark hair wearing a beige trench coat handing a small printed train ticket forward, on the right of frame {zhouyuan_trigger} young Chinese man with short black hair wearing a dark navy blue jacket and gray shirt reaching out to take the small paper ticket, warm amber bokeh, 50mm cinema lens, natural candid hands",
                "negative_prompt": neg,
                "reference_frames": {"reuse_prev_tail": False, "character_refs": [linlan_id, zhouyuan_id]},
                "seed": 100999,
                "source_paragraphs": ["P01"],
            },
        ],
    }
    return story, script, scenes, shots


class TestG3DirectorAndContinuity(unittest.TestCase):
    def test_01_storyboard_schema_and_traceability(self) -> None:
        story, script, scenes, shots = build_acceptance_storyboard_fixture()
        val = validate_storyboard_bundle(ACCEPTANCE_NOVEL, story, script, scenes, shots)
        self.assertTrue(val["ok"], msg=f"Traceability errors: {val['errors']}")
        self.assertEqual(val["shot_count"], 9)
        self.assertEqual(val["scene_count"], 2)

        cont = validate_continuity(shots, scenes)
        self.assertTrue(cont["ok"], msg=f"Unexpected continuity conflicts: {cont['conflicts']}")

    def test_02_injected_held_hand_conflict_detected_and_repaired(self) -> None:
        story, script, scenes, shots = build_acceptance_storyboard_fixture()
        broken = copy.deepcopy(shots)
        # Deliberately inject a held-hand conflict on S05:
        # S03/S04 end with Lin Lan holding blue_cup in RIGHT hand,
        # but we corrupt S05 start_state + prop_ownership + prompt to LEFT hand!
        s05 = next(s for s in broken["shots"] if s["shot_id"] == "S05")
        s05["start_state"]["characters"]["char_linlan"]["held_hand"] = "left_hand"
        s05["start_state"]["props"]["blue_cup"]["location"] = "left_hand"
        s05["prop_ownership"]["blue_cup"]["initial_hand"] = "left_hand"
        s05["positive_prompt"] = s05["positive_prompt"].replace("right hand", "left hand")
        s05["action_beats"] = ["林岚用左手把蓝色杯子稳稳放回木桌上"]

        # 1. Must detect the injected held-hand conflict
        bad_report = validate_continuity(broken, scenes)
        self.assertFalse(bad_report["ok"])
        dims = {c["dimension"] for c in bad_report["conflicts"]}
        self.assertIn("held_hand", dims)
        self.assertIn("prop_location", dims)

        # 2. Must repair automatically and re-validate cleanly
        fixed_shots, fixed_report = repair_continuity_conflicts(broken, scenes, max_rounds=2)
        self.assertTrue(fixed_report["ok"], msg=f"Remaining conflicts: {fixed_report['conflicts']}")
        self.assertGreaterEqual(len(fixed_report["repair_history"]), 1)

        fixed_s05 = next(s for s in fixed_shots["shots"] if s["shot_id"] == "S05")
        self.assertEqual(fixed_s05["start_state"]["characters"]["char_linlan"]["held_hand"], "right_hand")
        self.assertEqual(fixed_s05["start_state"]["props"]["blue_cup"]["location"], "right_hand")
        self.assertIn("right hand", fixed_s05["positive_prompt"])
        self.assertIn("右手", fixed_s05["action_beats"][0])

    def test_03_observed_state_only_confirmed_when_qa_passed(self) -> None:
        _, _, scenes, shots = build_acceptance_storyboard_fixture()
        cont = validate_continuity(shots, scenes)
        cont_fail = record_observed_shot_state(cont, "S03", {"blue_cup_hand": "left_hand"}, qa_passed=False, qa_notes=["wrong hand"])
        rec_fail = next(r for r in cont_fail["shots_continuity"] if r["shot_id"] == "S03")
        self.assertFalse(rec_fail["confirmed"])

        cont_pass = record_observed_shot_state(cont_fail, "S03", {"blue_cup_hand": "right_hand"}, qa_passed=True)
        rec_pass = next(r for r in cont_pass["shots_continuity"] if r["shot_id"] == "S03")
        self.assertTrue(rec_pass["confirmed"])

    def test_04_alias_binding_and_audio_duration_revision(self) -> None:
        reg = {
            "char_linlan": {"name": "林岚", "aliases": ["岚岚"]},
            "char_zhouyuan": {"name": "周远", "aliases": ["阿远"]},
        }
        res = resolve_character_aliases(ACCEPTANCE_NOVEL, reg, {})
        self.assertFalse(res["needs_user_confirmation"])
        self.assertEqual(res["resolved"]["林岚"], "char_linlan")
        self.assertEqual(res["resolved"]["周远"], "char_zhouyuan")

        est = estimate_chinese_speech_duration("车票带了吗？")
        self.assertGreaterEqual(est, 1.2)
        _, _, _, shots = build_acceptance_storyboard_fixture()
        revised = revise_shot_durations_from_audio(shots, {"S04": 4.2})
        s04 = next(s for s in revised["shots"] if s["shot_id"] == "S04")
        self.assertAlmostEqual(s04["duration_sec"], 4.8, places=2)

    def test_05_minimax_client_refuses_fabrication_without_key(self) -> None:
        client = MiniMaxM3Client(api_key="")
        self.assertFalse(client.is_configured)
        with self.assertRaises(MiniMaxAuthError):
            client.probe()

    def test_06_deepseek_default_client_refuses_fabrication_without_key(self) -> None:
        client = DirectorLLMClient(provider="deepseek", api_key="")
        self.assertEqual(client.provider, "deepseek")
        self.assertEqual(client.base_url, "https://api.deepseek.com/v1")
        self.assertEqual(client.model, "deepseek-chat")
        self.assertFalse(client.is_configured)
        with self.assertRaises(LLMAuthError):
            client.probe()


if __name__ == "__main__":
    unittest.main(verbosity=2)
