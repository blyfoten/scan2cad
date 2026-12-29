"""Vision models behind one call: ask(image, prompt, schema) -> dict.

Specs look like "claude:claude-opus-5-6", "claude-code:opus", "gemini:gemini-3.8-flash", "agy:MODEL" or
"replay:path/to/folder". Every live answer is cached on disk, so re-running a benchmark costs nothing
and an answer can be replayed later without network access.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from scan2cad.reading import prompts
from scan2cad.reading.schema import map_points

DEFAULT_CACHE = Path(".reading_cache")
MAX_TOKENS = 32000


class ModelError(RuntimeError):
    """The model gave no usable answer."""


def png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode the image")
    return buf.tobytes()


class Model:
    """Base class: subclasses implement _call and may override the coordinate convention."""

    spec = ""

    def __init__(self, name: str, effort: str = "high"):
        self.name, self.effort = name, effort
        self.calls: list[dict] = []

    def space(self, w: int, h: int) -> str:
        return prompts.PIXELS.format(w=w, h=h)

    def to_pixels(self, answer: dict, w: int, h: int) -> dict:
        return answer

    def from_pixels(self, x: float, y: float, w: int, h: int) -> tuple[float, float]:
        """The opposite of to_pixels for one point: a prompt must name positions the way the model is to answer."""
        return x, y

    def _call(self, image: bytes, prompt: str, schema: dict) -> tuple[dict, dict]:
        raise NotImplementedError

    def ask(self, image: np.ndarray, prompt: str, schema: dict, cache: Path | None = DEFAULT_CACHE) -> dict:
        """prompt must contain {space}; the answer comes back in pixels of `image`."""
        h, w = image.shape[:2]
        prompt = prompt.replace("{space}", self.space(w, h))
        data = png(image)
        key = hashlib.sha256(b"\0".join([
            self.spec.encode(), self.effort.encode(), prompt.encode(), json.dumps(schema, sort_keys=True).encode(), data,
        ])).hexdigest()[:24]
        file = cache / f"{key}.json" if cache else None
        if file and file.exists():
            record = json.loads(file.read_text(encoding="utf-8"))
            self.calls.append({**record["usage"], "cached": True})
        else:
            t0 = time.perf_counter()
            answer, usage = self._call(data, prompt, schema)
            usage = {**usage, "seconds": round(time.perf_counter() - t0, 1)}
            record = {"model": self.spec, "effort": self.effort, "answer": answer, "usage": usage}
            if file:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            self.calls.append({**usage, "cached": False})
        return self.to_pixels(record["answer"], w, h)


class Claude(Model):
    """Claude through the Anthropic API. Uses whatever credentials the SDK finds."""

    def __init__(self, name: str, effort: str = "high"):
        super().__init__(name, effort)
        self.spec = f"claude:{name}"

    def _call(self, image, prompt, schema):
        import anthropic

        client = anthropic.Anthropic()
        with client.messages.stream(
            model=self.name,
            max_tokens=MAX_TOKENS,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(image).decode()}},
                {"type": "text", "text": prompt},
            ]}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason != "end_turn":
            raise ModelError(f"{self.name} stopped with {message.stop_reason}")
        text = "".join(b.text for b in message.content if b.type == "text")
        return _parse(text), {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}


class ClaudeCode(Model):
    """Claude through the signed-in `claude` command, so usage counts against that login's plan.

    Only the command itself is used. ANTHROPIC_API_KEY is left out of its environment, because it would
    otherwise bill the API instead of the plan.
    """

    def __init__(self, name: str, effort: str = "high"):
        super().__init__(name, effort)
        self.spec = f"claude-code:{name}"

    def _call(self, image, prompt, schema):
        exe = shutil.which("claude")
        if not exe:
            raise ModelError("the claude command is not installed")
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        turn = {"type": "user", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(image).decode()}},
            {"type": "text", "text": prompt},
        ]}}
        cmd = [exe, "-p", "--model", self.name, "--effort", self.effort, "--tools", "", "--strict-mcp-config",
               "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json",
               "--verbose", "--json-schema", json.dumps(schema)]
        with tempfile.TemporaryDirectory() as cwd:  # away from any project instructions
            run = subprocess.run(cmd, input=json.dumps(turn) + "\n", capture_output=True, text=True,
                                 encoding="utf-8", timeout=1800, cwd=cwd, env=env)
        result = {}
        for line in run.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                result = event
        if not result or result.get("is_error"):
            raise ModelError(f"claude: {result.get('result') or run.stderr.strip()[-400:] or 'no result'}")
        usage = result.get("usage", {})
        answer = result.get("structured_output")
        return answer if isinstance(answer, dict) else _parse(result.get("result", "")), {
            "input_tokens": usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0)}


class Gemini(Model):
    """Gemini through google-genai. It reports positions on a 0-1000 scale rather than in pixels."""

    def __init__(self, name: str, effort: str = "high"):
        super().__init__(name, effort)
        self.spec = f"gemini:{name}"

    def space(self, w, h):
        return prompts.PER_MILLE

    def to_pixels(self, answer, w, h):
        return map_points(answer, lambda x, y: (x * w / 1000, y * h / 1000))

    def from_pixels(self, x, y, w, h):
        return x * 1000 / w, y * 1000 / h

    def _call(self, image, prompt, schema):
        from google import genai
        from google.genai import types

        # In a cloud environment the real key is added on the way out, so any value will do here.
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or "added-by-proxy")
        response = client.models.generate_content(
            model=self.name,
            contents=[types.Part.from_bytes(data=image, mime_type="image/png"), prompt],
            config={"response_mime_type": "application/json", "response_json_schema": schema},
        )
        usage = response.usage_metadata
        return _parse(response.text or ""), {
            "input_tokens": usage.prompt_token_count or 0,
            "output_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)}


class Antigravity(Model):
    """Gemini through the signed-in `agy` command, so usage counts against that login's plan.

    agy takes no image argument, so the picture is put in an otherwise empty folder for it to open.
    """

    def __init__(self, name: str, effort: str = "high"):
        super().__init__(name, effort)
        self.spec = f"agy:{name}"

    def space(self, w, h):
        return super().space(w, h) if self.name.startswith("claude") else prompts.PER_MILLE

    def to_pixels(self, answer, w, h):
        if self.name.startswith("claude"):
            return answer
        return map_points(answer, lambda x, y: (x * w / 1000, y * h / 1000))

    def from_pixels(self, x, y, w, h):
        return (x, y) if self.name.startswith("claude") else (x * 1000 / w, y * 1000 / h)

    def _call(self, image, prompt, schema):
        exe = shutil.which("agy") or shutil.which("agy", path=str(Path.home() / ".local" / "bin"))
        if not exe:
            raise ModelError("the agy command is not installed")
        with tempfile.TemporaryDirectory() as cwd:
            (Path(cwd) / "drawing.png").write_bytes(image)
            ask = ("Open the image drawing.png in the current folder and look at it. Do not run commands or write "
                   f"files; answer from what you see.\n\n{prompt}")
            run = subprocess.run([exe, "-p", ask, "--model", self.name, "--output-format", "json",
                                  "--json-schema", json.dumps(schema), "--disable-slash-commands"],
                                 capture_output=True, text=True, encoding="utf-8", timeout=1800, cwd=cwd,
                                 stdin=subprocess.DEVNULL, env={**os.environ, "AGY_CLI_DISABLE_AUTO_UPDATE": "1"})
        try:
            result = json.loads(run.stdout)
        except json.JSONDecodeError as e:
            raise ModelError(f"agy: {(run.stderr or run.stdout).strip()[-400:] or 'no result'}") from e
        result = result.get("result", result) if isinstance(result.get("result"), dict) else result
        if run.returncode or result.get("status", "SUCCESS") != "SUCCESS":
            raise ModelError(f"agy: {result.get('error') or run.stderr.strip()[-400:]}")
        usage = result.get("usage") or {}
        answer = result.get("structured_output")
        return answer if isinstance(answer, dict) else _parse(result.get("response") or ""), {
            "input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}


class Replay(Model):
    """Answers read from numbered files (1.json, 2.json, ...) in a folder; the last one repeats."""

    def __init__(self, name: str, effort: str = "high"):
        super().__init__(name, effort)
        self.spec = f"replay:{name}"
        self.files = sorted(Path(name).glob("*.json"), key=lambda p: int(p.stem))
        if not self.files:
            raise ModelError(f"no recorded answers in {name}")

    def ask(self, image, prompt, schema, cache=None):
        file = self.files[min(len(self.calls), len(self.files) - 1)]
        self.calls.append({"cached": True})
        return json.loads(file.read_text(encoding="utf-8"))


def _parse(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        answer = json.loads(text)
    except json.JSONDecodeError as e:
        raise ModelError(f"the answer was not valid JSON: {e}") from e
    if not isinstance(answer, dict):
        raise ModelError("the answer was not a JSON object")
    return answer


BACKENDS = {"claude": Claude, "claude-code": ClaudeCode, "gemini": Gemini, "agy": Antigravity, "replay": Replay}


def available() -> list[dict]:
    """Models this computer can use now, best first, for a menu. No request is made, so a sign-in may have expired."""
    out = []
    if shutil.which("agy") or shutil.which("agy", path=str(Path.home() / ".local" / "bin")):
        out.append({"spec": "agy:gemini-4-neon-low", "label": "Gemini Neon, your Antigravity plan"})
        out.append({"spec": "agy:claude-opus-5-5-high", "label": "Claude Opus 5.5, your Antigravity plan"})
    if shutil.which("claude"):
        out.append({"spec": "claude-code:opus", "label": "Claude Opus, your Claude plan"})
    return out


def open_model(spec: str, effort: str = "high") -> Model:
    kind, _, name = spec.partition(":")
    if kind not in BACKENDS or not name:
        raise ValueError(f"unknown model {spec!r}; use one of {', '.join(k + ':NAME' for k in BACKENDS)}")
    return BACKENDS[kind](name, effort)
