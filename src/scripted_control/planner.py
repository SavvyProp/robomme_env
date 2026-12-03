"""Dual-provider System 2 Frontier VLM Planner (Gemini via `google-genai` + OpenAI).

Both providers enforce the exact same bounded-depth JSON Schema (`SCRIPT_JSON_SCHEMA`),
scale normalized [0, 1000] `<y, x>` coordinates to image pixels, and compile through
`compile_script()` so System 1 sees identical canonical strings regardless of provider.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import logging
import os
import time
from typing import Any, Literal

import numpy as np
from PIL import Image

from scripted_control.compiler import compile_script, normalize_points_in_script
from scripted_control.global_prompt import (
    GLOBAL_SYSTEM_PROMPT,
    ExecutionLedger,
    build_turn_user_prompt,
)
from scripted_control.schema import (
    MacroScript,
    SCRIPT_JSON_SCHEMA,
    parse_macro_script,
)

logger = logging.getLogger(__name__)

ProviderName = Literal["gemini", "openai"]

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-pro",
    "openai": "gpt-4o",
}


@dataclasses.dataclass
class PlannerResult:
    """Structured output from a single System 2 planner call."""

    script: MacroScript
    compiled_script: str
    raw_response: str
    latency_s: float
    provider: str
    model_name: str


def subsample_frames(frames: list[np.ndarray], max_frames: int = 16) -> list[np.ndarray]:
    """Uniformly subsample a frame sequence while always preserving the first and last frame."""
    if not frames:
        return []
    if len(frames) <= max_frames:
        return list(frames)
    indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int).tolist()
    # Deduplicate while preserving order and guaranteeing last frame is included.
    deduped = list(dict.fromkeys(indices))
    if deduped[-1] != len(frames) - 1:
        deduped[-1] = len(frames) - 1
    return [frames[i] for i in deduped]


def _frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _build_gemini_schema() -> dict[str, Any]:
    """Convert SCRIPT_JSON_SCHEMA to Gemini's OpenAPI-subset schema (nullable instead of type list)."""

    def _convert(node: Any) -> Any:
        if isinstance(node, list):
            return [_convert(x) for x in node]
        if not isinstance(node, dict):
            return node

        # Handle `anyOf: [schema, {"type": "null"}]`
        if "anyOf" in node:
            non_null = [s for s in node["anyOf"] if not (isinstance(s, dict) and s.get("type") == "null")]
            has_null = len(non_null) < len(node["anyOf"])
            if len(non_null) == 1:
                converted = _convert(non_null[0])
                if has_null:
                    converted["nullable"] = True
                if "description" in node and "description" not in converted:
                    converted["description"] = node["description"]
                return converted

        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "additionalProperties":
                continue
            if k == "type" and isinstance(v, list):
                non_null_types = [t for t in v if t != "null"]
                out["type"] = non_null_types[0] if non_null_types else "string"
                if "null" in v:
                    out["nullable"] = True
            else:
                out[k] = _convert(v)
        return out

    return _convert(SCRIPT_JSON_SCHEMA)


class FrontierScriptPlanner:
    """Provider-agnostic System 2 planner supporting Gemini (`google-genai`) and OpenAI."""

    def __init__(
        self,
        provider: ProviderName = "gemini",
        model_name: str | None = None,
        *,
        image_size: tuple[int, int] = (256, 256),
        max_demo_frames: int = 16,
        max_replan_frames: int = 10,
        temperature: float = 0.0,
        max_retries: int = 3,
        api_key: str | None = None,
        base_url: str | None = None,
        system_prompt: str = GLOBAL_SYSTEM_PROMPT,
    ) -> None:
        if provider not in ("gemini", "openai"):
            raise ValueError(f"Unsupported provider {provider!r}; expected 'gemini' or 'openai'")
        self.provider: ProviderName = provider
        self.model_name = model_name or DEFAULT_MODELS[provider]
        self.image_size = image_size
        self.max_demo_frames = max_demo_frames
        self.max_replan_frames = max_replan_frames
        self.temperature = temperature
        self.max_retries = max_retries
        self.api_key = api_key
        self.base_url = base_url
        self.system_prompt = system_prompt

        self._client: Any = None
        self._gemini_schema = _build_gemini_schema()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        if self.provider == "gemini":
            from google import genai  # type: ignore[import-untyped]

            key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=key) if key else genai.Client()
        elif self.provider == "openai":
            from openai import OpenAI  # type: ignore[import-untyped]

            kwargs: dict[str, Any] = {}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def plan(
        self,
        *,
        task_goal: str,
        frames: list[np.ndarray],
        turn: int = 0,
        has_demo_video: bool = False,
        trigger_reason: str = "initial",
        ledger: ExecutionLedger | None = None,
        retrieved_examples: list[dict[str, Any]] | None = None,
    ) -> PlannerResult:
        """Query System 2 with inline JPEG frames and return a validated, compiled script."""
        max_frames = self.max_demo_frames if turn == 0 else self.max_replan_frames
        selected_frames = subsample_frames(frames, max_frames=max_frames)
        if not selected_frames:
            raise ValueError("FrontierScriptPlanner.plan() requires at least 1 visual frame")

        user_prompt = build_turn_user_prompt(
            task_goal=task_goal,
            turn=turn,
            has_demo_video=has_demo_video,
            trigger_reason=trigger_reason,
            ledger=ledger,
            retrieved_examples=retrieved_examples,
        )

        last_err: Exception | None = None
        t0 = time.monotonic()
        for attempt in range(1, self.max_retries + 1):
            try:
                raw_text = self._call_provider(user_prompt, selected_frames)
                script_norm = parse_macro_script(raw_text)
                script_px = normalize_points_in_script(script_norm, image_size=self.image_size)
                compiled = compile_script(script_px)
                latency_s = time.monotonic() - t0
                return PlannerResult(
                    script=script_px,
                    compiled_script=compiled,
                    raw_response=raw_text,
                    latency_s=latency_s,
                    provider=self.provider,
                    model_name=self.model_name,
                )
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "System 2 (%s/%s) attempt %d/%d failed: %s",
                    self.provider,
                    self.model_name,
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))

        raise RuntimeError(
            f"System 2 planner ({self.provider}/{self.model_name}) failed after {self.max_retries} attempts: {last_err}"
        ) from last_err

    def _call_provider(self, user_prompt: str, frames: list[np.ndarray]) -> str:
        if self.provider == "gemini":
            return self._call_gemini(user_prompt, frames)
        if self.provider == "openai":
            return self._call_openai(user_prompt, frames)
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_gemini(self, user_prompt: str, frames: list[np.ndarray]) -> str:
        from google.genai import types  # type: ignore[import-untyped]

        client = self._get_client()
        contents: list[Any] = [user_prompt]
        for idx, frame in enumerate(frames):
            label = "Current frame (ground coordinates here):" if idx == len(frames) - 1 else f"Frame {idx + 1}:"
            contents.append(label)
            contents.append(
                types.Part.from_bytes(
                    data=_frame_to_jpeg_bytes(frame),
                    mime_type="image/jpeg",
                )
            )

        config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=self._gemini_schema,
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text:
            raise ValueError(f"Empty Gemini response: {response!r}")
        return text

    def _call_openai(self, user_prompt: str, frames: list[np.ndarray]) -> str:
        client = self._get_client()
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for idx, frame in enumerate(frames):
            label = "Current frame (ground coordinates here):" if idx == len(frames) - 1 else f"Frame {idx + 1}:"
            user_content.append({"type": "text", "text": label})
            b64 = base64.b64encode(_frame_to_jpeg_bytes(frame)).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                }
            )

        response = client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "macro_script",
                    "strict": True,
                    "schema": SCRIPT_JSON_SCHEMA,
                },
            },
        )
        text = response.choices[0].message.content
        if not text:
            raise ValueError(f"Empty OpenAI response: {response!r}")
        return text


def format_retrieval_debug_summary(result: PlannerResult) -> dict[str, Any]:
    """Serializable summary for episode logs."""
    return {
        "provider": result.provider,
        "model_name": result.model_name,
        "latency_s": round(result.latency_s, 4),
        "construct": result.script.primary_construct,
        "expects_replan": result.script.expects_replan,
        "compiled_script": result.compiled_script,
        "reasoning": result.script.reasoning,
    }
