"""Optional Google Gemini VLM integration for brief parsing & Top-K crop verification."""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BriefPlan:
    """Structured task strategy extracted from a natural-language brief."""

    answer_mode: str  # "locate" | "measure" | "align"
    prefer_detector: str  # "etd" | "bse" | "inlens" | "lvd"
    target_scale_um: float
    rationale: str
    used_gemini: bool


@dataclass(frozen=True)
class CandidateChoice:
    """Selected candidate index from Top-K zoomed crops."""

    best_index: int
    confidence: float
    rationale: str
    used_gemini: bool


def _fallback_parse_brief(brief: str, answer_hint: str | None = None) -> BriefPlan:
    text = brief.lower()
    mode = answer_hint if answer_hint in ("locate", "measure", "align") else "locate"
    if answer_hint is None:
        if any(k in text for k in ("measure", "width", "diameter", "pitch", "spacing", "thickness")):
            mode = "measure"
        elif any(k in text for k in ("align", "stigmator", "astigmatism", "source")) and "find" not in text:
            mode = "align"

    det = "etd"
    scale_um = 2.0
    if any(k in text for k in ("nanocube", "100 nm", "100nm")):
        det = "bse"
        scale_um = 0.1
    elif any(k in text for k in ("gold", "au ", "metallic", "high-z", "particle under")):
        det = "bse"
        scale_um = 1.0
    elif any(k in text for k in ("resist", "grating", "bridge", "0.5 um")):
        det = "etd"
        scale_um = 0.5
    elif any(k in text for k in ("cantilever", "electrode", "shuttle")):
        det = "etd"
        scale_um = 10.0

    return BriefPlan(
        answer_mode=mode,
        prefer_detector=det,
        target_scale_um=scale_um,
        rationale="deterministic_keyword_parser",
        used_gemini=False,
    )


def _array_to_png_bytes(frame: np.ndarray) -> bytes:
    arr = np.asarray(frame)
    if arr.dtype == np.uint16:
        lo, hi = np.percentile(arr, (0.5, 99.5))
        scaled = (arr.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0))
        u8 = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8)
    if max(im.size) > 512:
        im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class GeminiSEMVerifier:
    """Uses Gemini (`google-genai`) for brief planning & Top-K candidate confirmation.

    Falls back gracefully to deterministic CV when `GEMINI_API_KEY` is absent.
    """

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model = model
        self._client: Any = None
        if self.api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def parse_brief(self, brief: str, specimen: str = "", answer_hint: str | None = None) -> BriefPlan:
        """Parse challenge brief via Gemini JSON response, falling back to heuristics."""
        fallback = _fallback_parse_brief(brief, answer_hint=answer_hint)
        if not self.available or not brief.strip():
            return fallback

        prompt = (
            "You are assisting an autonomous Scanning Electron Microscope (SEM) agent.\n"
            f"Specimen: {specimen or 'unknown'}\n"
            f"Challenge brief: {brief}\n"
            f"Server answer type hint: {answer_hint or 'unknown'}\n\n"
            "Return ONLY compact JSON with keys:\n"
            '  "answer_mode": "locate" | "measure" | "align",\n'
            '  "prefer_detector": "etd" | "bse" | "inlens" | "lvd",\n'
            '  "target_scale_um": float (expected defect/feature size in micrometers),\n'
            '  "rationale": short string.\n'
        )
        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            data = json.loads(resp.text)
            mode = str(data.get("answer_mode", fallback.answer_mode))
            if answer_hint in ("locate", "measure", "align"):
                mode = answer_hint
            det = str(data.get("prefer_detector", fallback.prefer_detector)).lower()
            if det not in ("etd", "bse", "inlens", "lvd"):
                det = fallback.prefer_detector
            scale = float(data.get("target_scale_um", fallback.target_scale_um))
            return BriefPlan(
                answer_mode=mode,
                prefer_detector=det,
                target_scale_um=max(0.05, min(200.0, scale)),
                rationale=str(data.get("rationale", "gemini")),
                used_gemini=True,
            )
        except Exception:
            return fallback

    def choose_best_candidate(
        self,
        crops: list[np.ndarray],
        brief: str,
    ) -> CandidateChoice:
        """Ask Gemini Vision to pick which candidate SEM image best shows the target defect."""
        if not crops:
            return CandidateChoice(0, 0.0, "no_crops", used_gemini=False)
        if not self.available or len(crops) == 1:
            return CandidateChoice(0, 0.7, "cv_top_ranked", used_gemini=False)

        try:
            from google.genai import types

            parts: list[Any] = [
                f"You are inspecting {len(crops)} zoomed SEM candidate images (indexed 0 to {len(crops)-1}) "
                f"for the task: '{brief}'.\n"
                "Choose the single image index that genuinely shows the target defect or structure, "
                "ignoring normal periodic lines, empty substrate, or minor dust specks.\n"
                'Return ONLY JSON: {"best_index": int, "confidence": float 0..1, "rationale": str}.'
            ]
            for idx, crop in enumerate(crops):
                parts.append(f"Candidate {idx}:")
                parts.append(types.Part.from_bytes(data=_array_to_png_bytes(crop), mime_type="image/png"))

            resp = self._client.models.generate_content(
                model=self.model,
                contents=parts,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            data = json.loads(resp.text)
            idx = int(data.get("best_index", 0))
            if not (0 <= idx < len(crops)):
                idx = 0
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.7))))
            return CandidateChoice(
                best_index=idx,
                confidence=conf,
                rationale=str(data.get("rationale", "gemini_vision")),
                used_gemini=True,
            )
        except Exception:
            return CandidateChoice(0, 0.6, "gemini_fallback_to_cv", used_gemini=False)
