"""Persistent status tracker writing reports/status.json and PROGRESS.md atomically."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.paths import atomic_write_json, atomic_write_text, ensure_within_project, get_project_root


def get_status_path() -> Path:
    return ensure_within_project(get_project_root() / "reports" / "status.json")


def get_progress_path() -> Path:
    return ensure_within_project(get_project_root() / "PROGRESS.md")


def load_status() -> dict[str, Any]:
    p = get_status_path()
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "project_root": str(get_project_root()),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": {
            "G0": {"status": "pending", "title": "环境与隔离", "runs": []},
            "G1": {"status": "pending", "title": "最小闭环", "runs": []},
            "G2": {"status": "pending", "title": "角色工作流", "runs": []},
            "G3": {"status": "pending", "title": "导演与分镜", "runs": []},
            "G4": {"status": "pending", "title": "有声短片", "runs": []},
            "G5": {"status": "pending", "title": "正式交付", "runs": []},
        },
        "external_blockers": [],
    }


def record_stage_update(
    stage: str,
    status: str,
    *,
    command: str,
    input_version: str,
    outputs: list[str],
    duration_sec: float,
    metrics: dict[str, Any] | None = None,
    errors: list[str] | None = None,
    next_step: str = "",
) -> dict[str, Any]:
    data = load_status()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data["updated_at"] = now
    st = data["stages"].setdefault(stage, {"status": status, "title": stage, "runs": []})
    st["status"] = status
    st["last_updated"] = now
    st["runs"].append(
        {
            "timestamp": now,
            "status": status,
            "command": command,
            "input_version": input_version,
            "outputs": outputs,
            "duration_sec": round(duration_sec, 2),
            "metrics": metrics or {},
            "errors": errors or [],
            "next_step": next_step,
        }
    )
    atomic_write_json(get_status_path(), data)
    render_progress_md(data)
    return data


def add_blocker(blocker_id: str, stage: str, description: str, resolution: str) -> dict[str, Any]:
    data = load_status()
    blockers = data.setdefault("external_blockers", [])
    blockers = [b for b in blockers if b.get("id") != blocker_id]
    blockers.append(
        {
            "id": blocker_id,
            "stage": stage,
            "description": description,
            "resolution": resolution,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    data["external_blockers"] = blockers
    data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(get_status_path(), data)
    render_progress_md(data)
    return data


def render_progress_md(data: dict[str, Any]) -> None:
    lines = [
        "# 开发进度与验收记录（PROGRESS）",
        "",
        f"- 项目根目录：`{data.get('project_root')}`",
        f"- 最近更新时间：`{data.get('updated_at')}`",
        f"- 状态数据源：`reports/status.json`",
        "",
        "## 阶段总览",
        "",
        "| 阶段 | 名称 | 状态 | 最近更新 |",
        "|---|---|---|---|",
    ]
    for k in ["G0", "G1", "G2", "G3", "G4", "G5"]:
        st = data["stages"].get(k, {})
        lines.append(
            f"| {k} | {st.get('title', k)} | `{st.get('status', 'pending')}` | {st.get('last_updated', '-')} |"
        )

    blockers = data.get("external_blockers", [])
    if blockers:
        lines += ["", "## 外部阻塞项", ""]
        for b in blockers:
            lines.append(f"- **[{b['stage']}] `{b['id']}`**: {b['description']}  ")
            lines.append(f"  解决方式：{b['resolution']}")

    lines += ["", "## 阶段执行明细", ""]
    for k in ["G0", "G1", "G2", "G3", "G4", "G5"]:
        st = data["stages"].get(k, {})
        runs = st.get("runs", [])
        if not runs:
            continue
        lines.append(f"### {k} — {st.get('title', k)} (`{st.get('status')}`)")
        lines.append("")
        for r in runs:
            lines.append(f"- **时间**：`{r['timestamp']}` | **结果**：`{r['status']}` | **耗时**：`{r['duration_sec']}s`")
            lines.append(f"  - **命令**：`{r['command']}`")
            lines.append(f"  - **输入版本**：`{r['input_version']}`")
            if r.get("outputs"):
                lines.append(f"  - **输出路径**：{', '.join(f'`{o}`' for o in r['outputs'])}")
            if r.get("metrics"):
                lines.append(f"  - **指标**：`{json.dumps(r['metrics'], ensure_ascii=False)}`")
            if r.get("errors"):
                lines.append(f"  - **错误/告警**：{'; '.join(r['errors'])}")
            if r.get("next_step"):
                lines.append(f"  - **下一步**：{r['next_step']}")
        lines.append("")

    atomic_write_text(get_progress_path(), "\n".join(lines) + "\n")
