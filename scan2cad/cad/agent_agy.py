"""Run the scan2cad agent through Antigravity CLI (`agy` headless) with Gemini 4 Neon.

When the `agy` CLI is installed and signed in on this machine, `agy -p ... --output-format stream-json`
drives scan2cad's MCP server (`scan2cad/cad/mcp_server.py`) discovered automatically via a temporary
workspace `.agents/mcp_config.json` file.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from scan2cad.cad.agent import SYSTEM, Event, Session
from scan2cad.cad.convert import Prepared
from scan2cad.cad.feedback import FeedbackLog, build_report, write_run_report

DEFAULT_MODEL = "gemini-4-neon-high"
TIME_LIMIT_S = 20 * 60


def agy_cli() -> str | None:
    exe = shutil.which("agy")
    if exe:
        return exe
    local = Path.home() / ".local" / "bin" / "agy"
    return str(local) if local.exists() and os.access(local, os.X_OK) else None


def status() -> dict:
    """Whether the local `agy` CLI is installed and usable."""
    exe = agy_cli()
    if not exe:
        return {"available": False, "reason": "the agy CLI is not installed on this machine"}
    return {"available": True, "model": DEFAULT_MODEL, "path": exe}


def run_agent_agy(
    prep: Prepared,
    on_event: Event | None = None,
    session: Session | None = None,
    model: str = DEFAULT_MODEL,
    time_limit_s: int = TIME_LIMIT_S,
    drawing: str = "drawing",
) -> Session:
    """Run headless `agy` (Gemini 4 Neon) against scan2cad's MCP server."""
    exe = agy_cli()
    if not exe:
        raise RuntimeError("the agy CLI is not installed")
    session = session or Session(prep)
    emit = on_event or (lambda e: None)

    work = Path(tempfile.mkdtemp(prefix="scan2cad_agy_"))
    state_dir = work / "state"
    agents_dir = work / ".agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    with open(work / "prep.pkl", "wb") as f:
        pickle.dump(prep, f)

    fb_dir = FeedbackLog(drawing, f"agy:{model}").dir
    session.feedback_dir = fb_dir  # type: ignore[attr-defined]

    # Antigravity CLI discovers workspace MCP servers from `<cwd>/.agents/mcp_config.json`.
    mcp_cfg = {
        "mcpServers": {
            "scan2cad": {
                "command": sys.executable,
                "args": [
                    "-m", "scan2cad.cad.mcp_server",
                    "--prepared", str(work / "prep.pkl"),
                    "--state", str(state_dir),
                    "--feedback", str(fb_dir),
                    "--drawing", drawing,
                    "--backend", f"agy:{model}",
                ],
                "timeoutSeconds": 600,
            }
        }
    }
    (agents_dir / "mcp_config.json").write_text(json.dumps(mcp_cfg, indent=2), encoding="utf-8")

    page = prep.page
    prompt = (
        f"{SYSTEM}\n\n"
        f"TASK:\n"
        f"Convert the drawing loaded in the `scan2cad` MCP server tools to CAD. "
        f"Page {page.gray.shape[1]} x {page.gray.shape[0]} px"
        f"{', vector PDF' if page.vectors else ''}"
        f"{f', sheet {page.paper_mm[0]:.0f} x {page.paper_mm[1]:.0f} mm' if page.paper_mm else ''}. "
        f"Use ONLY the `scan2cad` MCP server tools (`view_drawing`, `run_conversion`, `read_text`, "
        f"`list_pens`, `view_pens`, `edit_plan`, `list_items`, `report_issue`, `finish`) via `call_mcp_tool` "
        f"or direct MCP tool calls — do NOT run shell commands or inspect host files. "
        f"Important: as you work, also evaluate the `scan2cad` MCP API and tools themselves for the "
        f"development team. Whenever a tool, parameter, edit action, constraint, view mode, or error message "
        f"has a shortcoming or forces a clunky workaround, call `report_issue` with `category='tools'` and a "
        f"concrete improvement suggestion. Always end by calling the `scan2cad` `finish` tool with a thorough, "
        f"actionable `tool_feedback` report for the dev team covering tool/API shortcomings and suggested upgrades."
    )
    if prep.ai:
        prompt += f"\nA first quick reading of the sheet: {json.dumps(prep.ai, ensure_ascii=False)}"

    cmd = [
        exe,
        "-p", prompt,
        "--model", model,
        "--output-format", "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--print-timeout", f"{time_limit_s}s",
    ]

    state_file = state_dir / "state.pkl"
    seen = {"mtime": 0.0}

    def load_state() -> bool:
        try:
            m = state_file.stat().st_mtime
        except FileNotFoundError:
            return False
        if m <= seen["mtime"]:
            return False
        try:
            with open(state_file, "rb") as f:
                st = pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError):
            return False
        seen["mtime"] = m
        session.result, session.params, session.user_scale = st["result"], st["params"], st["user_scale"]
        session.runs, session.done = st["runs"], st["done"]
        session.issues = st.get("issues", [])
        return True

    proc = subprocess.Popen(
        cmd,
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stop = threading.Event()

    def watch_state():
        while not stop.wait(1.0):
            if load_state():
                emit({"type": "result", "runs": session.runs})

    watcher = threading.Thread(target=watch_state, daemon=True)
    watcher.start()
    timer = threading.Timer(time_limit_s + 30, proc.kill)
    timer.start()

    final: dict = {}
    step_buf: dict[int, list[str]] = {}
    seen_tools: set[int] = set()
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = msg.get("event")
            if ev == "step_update":
                su = msg.get("step_update") or {}
                idx = int(su.get("step_index", -1))
                stype = su.get("step_type", "")
                state = su.get("state", "")
                delta = su.get("text_delta") or ""
                if delta:
                    step_buf.setdefault(idx, []).append(delta)
                if state == "DONE" and idx in step_buf:
                    text = "".join(step_buf.pop(idx)).strip()
                    if text:
                        emit({"type": "say", "text": text})
                # Emit tool call log entries when scan2cad MCP tool steps appear.
                if stype == "tool" and su.get("tool_name") == "call_mcp_tool" and idx not in seen_tools:
                    seen_tools.add(idx)
                    params = (su.get("tool_info") or {}).get("parameters") or {}
                    tname = str(params.get("ToolName") or "mcp_tool").removeprefix("mcp__scan2cad__")
                    targs = params.get("Arguments") if isinstance(params.get("Arguments"), dict) else {}
                    emit({"type": "tool", "name": tname, "input": targs})
            elif ev == "result":
                final = msg.get("result") or {}
        proc.wait()
    finally:
        timer.cancel()
        stop.set()
        watcher.join(timeout=5)

    load_state()
    err = proc.stderr.read() if proc.stderr else ""
    if (final.get("status") and final.get("status") != "SUCCESS") or proc.returncode not in (0, None):
        reason = final.get("error") or err.strip()[-500:] or f"exit code {proc.returncode}"
        emit({"type": "error", "text": f"Antigravity CLI: {reason}"})
    if session.result is None:
        session.run()
    FeedbackLog(drawing, f"agy:{model}", folder=fb_dir).write({
        "event": "usage",
        "backend": f"agy:{model}",
        "usage": final.get("usage", {}),
        "duration_s": round(float(final.get("duration_seconds", 0))),
        "turns": final.get("num_turns"),
    })
    write_run_report(fb_dir)
    build_report(fb_dir.parent)
    emit({
        "type": "done",
        "summary": (session.done or {}).get("summary", final.get("response") or "Stopped."),
        "quality": (session.done or {}).get("quality", "unknown"),
        "tool_feedback": (session.done or {}).get("tool_feedback"),
        "issues": list(session.issues),
        "usage": final.get("usage", {}),
        "cost_usd": None,
        "backend": f"agy:{model}",
    })
    shutil.rmtree(work, ignore_errors=True)
    return session
