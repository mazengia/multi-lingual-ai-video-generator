#!/usr/bin/env python3
"""
AI Video Generator  -  a local, InVideo-AI-style "topic -> finished video" pipeline in native Python.

Pipeline
    1. SCRIPT     topic  -> scenes (LLM: Anthropic / OpenAI-compatible / Ollama, or your own text/JSON,
                            or an offline template when nothing else is available)
    2. VOICE      narration -> speech (edge-tts / gTTS / pyttsx3 / espeak-ng / macOS say / silent)
    3. VISUALS    per-scene background (procedural art, local images, Pexels stock, Pollinations AI images)
    3b. FOOTAGE   (--clips) REAL moving video per shot: Pexels stock, AI-generated video (fal.ai /
                  Replicate) or your own clips, planned by an LLM "director" -> see real_video.py
    4. RENDER     Ken-Burns motion, animated headings, word-timed captions, cross-fades, progress bar
    5. MUX        H.264 + AAC MP4 through ffmpeg (optional background music with auto-ducking),
                  plus .srt subtitles and a .png thumbnail

Hard requirements : Python 3.9+, Pillow, numpy, ffmpeg (system install, or `pip install imageio-ffmpeg`)
Optional          : edge-tts, gTTS, pyttsx3 (voices) - see README.md

Quick start
    python ai_video_generator.py --selftest
    python ai_video_generator.py "The history of the Internet" -o internet.mp4
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import real_video
from illustrations import DESIGN_H, DESIGN_W, MOTIFS, Stage

__version__ = "2.0.0"
SAMPLE_RATE = 44100
USER_AGENT = "Mozilla/5.0 (AI-Video-Generator/1.0)"
RESAMPLE = getattr(Image, "Resampling", Image)
BILINEAR, BICUBIC, LANCZOS = RESAMPLE.BILINEAR, RESAMPLE.BICUBIC, RESAMPLE.LANCZOS


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------
# ffmpeg discovery
# --------------------------------------------------------------------------------------
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit(
            "ffmpeg not found. Install it (https://ffmpeg.org/download.html) "
            "or run:  pip install imageio-ffmpeg"
        )


FFMPEG = find_ffmpeg()


def ffmpeg_has_amix_normalize() -> bool:
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-h", "filter=amix"],
                             capture_output=True, text=True, timeout=20)
        return "normalize" in (out.stdout + out.stderr)
    except Exception:
        return False


def run_ffmpeg(args: List[str]) -> None:
    proc = subprocess.run([FFMPEG, "-y", "-loglevel", "error"] + args,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()}")


# --------------------------------------------------------------------------------------
# Configuration, themes, data model
# --------------------------------------------------------------------------------------
THEMES = {
    "ocean":  dict(palette=[(6, 20, 54), (12, 84, 140), (0, 168, 190)],   accent=(0, 214, 201)),
    "sunset": dict(palette=[(45, 12, 60), (170, 40, 90), (250, 140, 60)], accent=(255, 196, 77)),
    "forest": dict(palette=[(8, 36, 28), (22, 92, 66), (120, 190, 110)],  accent=(190, 240, 120)),
    "neon":   dict(palette=[(14, 6, 40), (80, 20, 160), (230, 40, 160)],  accent=(60, 240, 255)),
    "mono":   dict(palette=[(14, 14, 18), (44, 46, 56), (110, 114, 130)], accent=(240, 240, 240)),
}

ASPECTS = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1080, 1080)}

LANG_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "ar": "Arabic",
              "am": "Amharic", "pt": "Portuguese", "it": "Italian", "hi": "Hindi", "sw": "Swahili",
              "zh": "Chinese", "ja": "Japanese"}

EDGE_VOICES = {"en": "en-US-AriaNeural", "es": "es-ES-ElviraNeural", "fr": "fr-FR-DeniseNeural",
               "de": "de-DE-KatjaNeural", "ar": "ar-SA-ZariyahNeural", "am": "am-ET-MekdesNeural",
               "pt": "pt-BR-FranciscaNeural", "it": "it-IT-ElsaNeural", "hi": "hi-IN-SwaraNeural",
               "sw": "sw-KE-ZuriNeural", "zh": "zh-CN-XiaoxiaoNeural", "ja": "ja-JP-NanamiNeural"}


@dataclass
class Config:
    width: int = 1280
    height: int = 720
    fps: int = 30
    theme: str = "ocean"
    lang: str = "en"
    tone: str = "friendly and informative"
    scenes: int = 6
    duration: int = 60               # target seconds, used as a hint for the LLM
    llm: str = "auto"                # auto | anthropic | openai | ollama | template
    llm_model: str = ""
    tts: str = "auto"                # auto | edge | gtts | pyttsx3 | espeak | say | tone | none
    voice: str = ""
    voice_pitch: str = "+0Hz"
    speech_rate: float = 1.0
    laugh_dir: Optional[str] = None
    images: str = "auto"             # auto | procedural | local | pexels | pollinations
    media_dir: Optional[str] = None
    music: Optional[str] = None
    music_volume: float = 0.14
    font: Optional[str] = None
    captions: bool = True
    progress_bar: bool = True
    lead: float = 0.35               # silence before narration in each scene
    tail: float = 0.55               # silence after narration in each scene
    transition: float = 0.6          # cross-fade length
    min_scene: float = 3.0
    crf: int = 20
    preset: str = "medium"
    seed: int = 7
    keep_temp: bool = False
    workdir: Optional[str] = None
    clips: real_video.ClipSettings = field(default_factory=real_video.ClipSettings)  # real footage


@dataclass
class Scene:
    heading: str
    narration: str
    keywords: List[str] = field(default_factory=list)
    visual: Optional[dict] = None
    brief: str = ""                  # what the camera should SEE (author's "Visual:" note)
    # ---- filled in by the pipeline ----
    clip: Optional[real_video.ClipReader] = None
    audio: Optional[np.ndarray] = None
    audio_dur: float = 0.0
    start: float = 0.0
    duration: float = 0.0
    captions: List[Tuple[float, float, str]] = field(default_factory=list)  # global times
    bg: Optional[Image.Image] = None


@dataclass
class Script:
    title: str
    scenes: List[Scene]

    def to_json(self) -> dict:
        return {"title": self.title,
                "scenes": [{"heading": s.heading, "narration": s.narration, "keywords": s.keywords,
                            **({"brief": s.brief} if s.brief else {}),
                            **({"visual": s.visual} if s.visual else {})}
                           for s in self.scenes]}

    @staticmethod
    def from_json(data: dict) -> "Script":
        scenes = []
        for s in data["scenes"]:
            narration = str(s.get("narration", "")).strip()
            if not narration:
                continue
            kws = s.get("keywords", [])
            if isinstance(kws, str):
                kws = [k.strip() for k in kws.split(",") if k.strip()]
            visual = s.get("visual")
            if visual is not None and not isinstance(visual, dict):
                raise ValueError("A scene's visual must be a JSON object.")
            scenes.append(Scene(heading=str(s.get("heading", "")).strip(), narration=narration,
                                keywords=[str(k) for k in kws], visual=visual,
                                brief=str(s.get("brief", "")).strip()))
        if not scenes:
            raise ValueError("Script has no scenes with narration text.")
        return Script(title=str(data.get("title", "Untitled")).strip() or "Untitled", scenes=scenes)


# --------------------------------------------------------------------------------------
# 1. SCRIPT GENERATION
# --------------------------------------------------------------------------------------
STOPWORDS = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its just me more most my no nor not of off on once only or other our out over own same
she should so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who whom why will with you your""".split())


def extract_keywords(text: str, k: int = 3) -> List[str]:
    words = re.findall(r"[A-Za-z][A-Za-z'-]{3,}|[\u1200-\u137F]+", text.lower())
    freq: dict = {}
    for w in words:
        if w not in STOPWORDS:
            freq[w] = freq.get(w, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def http_json(url: str, payload: Optional[dict], headers: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_llm_prompt(topic: str, cfg: Config) -> str:
    lang = LANG_NAMES.get(cfg.lang, cfg.lang)
    words_total = int(cfg.duration * 2.4)
    per_scene = max(15, words_total // max(1, cfg.scenes))
    return (
        f'You are a professional video scriptwriter. Write the script for a short explainer video about: "{topic}".\n'
        f"Language of the narration: {lang}. Tone: {cfg.tone}.\n"
        f"Create exactly {cfg.scenes} scenes. Scene 1 is a strong hook/introduction; the last scene is a "
        f"conclusion with a short call to action. Each narration is about {per_scene} words, plain spoken "
        f"sentences only (no stage directions, no emojis, no markdown).\n"
        "Return ONLY valid JSON, nothing before or after it, in exactly this shape:\n"
        '{"title": "short video title", "scenes": [{"heading": "max 5 words", "narration": "spoken text", '
        '"keywords": ["2-4 English words describing a fitting stock photo"], '
        '"brief": "one English sentence describing what the camera SEES: a concrete real-world action in a place"}]}'
    )


def parse_llm_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("LLM did not return JSON")
    return json.loads(text[start:end + 1])


def llm_anthropic(prompt: str, cfg: Config) -> str:
    key = os.environ["ANTHROPIC_API_KEY"]
    model = cfg.llm_model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    out = http_json("https://api.anthropic.com/v1/messages",
                    {"model": model, "max_tokens": 4000, "messages": [{"role": "user", "content": prompt}]},
                    {"x-api-key": key, "anthropic-version": "2023-06-01"})
    return "".join(b.get("text", "") for b in out["content"])


def llm_openai(prompt: str, cfg: Config) -> str:
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = cfg.llm_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    key = os.getenv("OPENAI_API_KEY", "")
    out = http_json(f"{base}/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7},
                    {"Authorization": f"Bearer {key}"})
    return out["choices"][0]["message"]["content"]


def ollama_host() -> str:
    return os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


def ollama_available() -> bool:
    try:
        urllib.request.urlopen(ollama_host() + "/api/tags", timeout=1.5)
        return True
    except Exception:
        return False


def llm_ollama(prompt: str, cfg: Config) -> str:
    model = cfg.llm_model or os.getenv("OLLAMA_MODEL", "llama3.1")
    out = http_json(ollama_host() + "/api/chat",
                    {"model": model, "stream": False, "format": "json",
                     "messages": [{"role": "user", "content": prompt}]}, {}, timeout=600)
    return out["message"]["content"]


def template_script(topic: str, n: int) -> Script:
    """Offline fallback. Generic structure only - use an LLM or --text/--script for real content."""
    t = topic.strip().rstrip(".?!") or "this topic"
    pool = [
        ("Introduction", f"Have you ever wondered about {t}? In this short video we will walk through what it is, "
                         f"why it matters, and how you can start using it today."),
        ("What Is It?", f"At its core, {t} is about understanding a few main ideas and putting them to practical use. "
                        f"Let us begin with a clear and simple definition."),
        ("Why It Matters", f"{t} matters because it shapes how we learn, work, and make decisions. "
                           f"Knowing the basics gives you a real advantage."),
        ("Key Ideas", "There are a few key ideas to remember. Focus on the fundamentals first, "
                      "build on them step by step, and learn from real examples."),
        ("Real World Examples", f"You can already see {t} at work in everyday life. Looking at real examples "
                                f"makes the concepts easier to understand and remember."),
        ("Common Mistakes", "Beginners often try to do too much at once. Start small, stay consistent, "
                            "and do not be afraid to learn from your mistakes."),
        ("How To Start", "The best way to begin is simple. Pick one small goal, practice regularly, "
                         "and track your progress along the way."),
        ("Conclusion", f"That was a quick overview of {t}. If you found it useful, like, share, and subscribe "
                       f"for more. Thanks for watching!"),
    ]
    n = max(2, n)
    mid = pool[1:-1]
    if n - 2 <= len(mid):
        idx = np.linspace(0, len(mid) - 1, n - 2).round().astype(int) if n > 2 else []
        chosen = [pool[0]] + [mid[i] for i in idx] + [pool[-1]]
    else:  # more scenes than templates: cycle the middle ones
        chosen = [pool[0]] + [mid[i % len(mid)] for i in range(n - 2)] + [pool[-1]]
    words = [w for w in re.findall(r"[A-Za-z]+", t) if w.lower() not in STOPWORDS][:3] or ["abstract"]
    scenes = [Scene(h, txt, words[:2] + [extra]) for (h, txt), extra in
              zip(chosen, ["background", "concept", "people", "technology", "city", "nature", "team", "sunrise"] * 2)]
    return Script(title=t[:1].upper() + t[1:], scenes=scenes)


_STORYBOARD = re.compile(r"(?im)^\s*#{1,4}\s*Scene\s*\d+")
_MARKER = re.compile(r"(?i)\*{0,2}\b(Visual|Narrat\w*)\b\s*:?\s*\*{0,2}\s*:?\s*\*{0,2}")
_DIALOGUE_LINE = re.compile(r"^\s*(?:\*\*)?([^:፦፡\n*]{1,40}?)(?:\*\*)?[:፦፡]\s*(.+?)\s*$")
_DIALOGUE_ACTION = re.compile(r"\(\s*([^)]*)\s*\)|\[\s*([^\]]*)\s*\]")
_LAUGHTER_ACTION = re.compile(
    r"(?i)\b(?:laugh(?:s|ed|ing)?|chuckl(?:e|es|ed|ing)?)\b|"
    r"እየሳ(?:ቀ|ቁ|ቅ)(?:ች|ው|ችሁ|ችኋል)?|በሳቅ|ሳቀች|ሳቀ"
)
_AMHARIC_SPEAKERS = {
    "husband": "male", "father": "male", "dad": "male", "man": "male", "male": "male",
    "older man": "male", "old man": "male", "አባት": "male", "ባል": "male",
    "wife": "female", "mother": "female", "mom": "female", "woman": "female", "female": "female",
    "older woman": "female", "old woman": "female", "እናት": "female", "ሚስት": "female",
    "child": "child", "kid": "child", "son": "child", "daughter": "child", "boy": "child",
    "girl": "child", "children": "child", "helen": "child", "ሄለን": "child", "ልጅ": "child",
    "all": "all", "everyone": "all", "everybody": "all", "ሁሉም": "all",
}


def dialogue_speech_parts(text: str) -> List[Tuple[str, str]]:
    """Split a dialogue line into spoken text and recognized laugh actions."""
    parts: List[Tuple[str, str]] = []
    start = 0
    for match in _DIALOGUE_ACTION.finditer(text):
        spoken = text[start:match.start()].strip()
        if spoken:
            parts.append(("speech", spoken))
        action = match.group(1) or match.group(2) or ""
        if _LAUGHTER_ACTION.search(action):
            parts.append(("laugh", action))
        start = match.end()
    spoken = text[start:].strip()
    if spoken:
        parts.append(("speech", spoken))
    return parts


def parse_dialogue(text: str) -> List[Tuple[str, str]]:
    """Return labeled speaker lines when all non-empty lines use `Speaker: words`."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    dialogue = []
    for line in lines:
        line = line.replace("**", "").strip()
        match = _DIALOGUE_LINE.fullmatch(line)
        if not match:
            return []
        speaker, words = match.group(1).strip(), match.group(2).strip()
        if not speaker or not words:
            return []
        dialogue.append((speaker, words))
    labels = {re.sub(r"[\s_-]+", " ", speaker.casefold()).strip()
              for speaker, _ in dialogue}
    return dialogue if len(labels) > 1 or labels <= _AMHARIC_SPEAKERS.keys() else []


def _clean_narration(raw: str) -> str:
    dialogue = parse_dialogue(raw)
    if dialogue:
        return "\n".join(f"{speaker}: {words}" for speaker, words in dialogue)
    out = []
    for para in re.split(r"\n\s*\n|\n(?=\s*[-*]\s)", raw.strip()):
        line = " ".join(l.strip() for l in para.splitlines())
        line = re.sub(r"^\s*[-*•]\s+", "", line).replace("**", "").replace("__", "").strip()
        line = line.strip('"\u201c\u201d').strip()
        if line and line[-1].isalnum():
            line += "."
        if line:
            out.append(line)
    return " ".join(out)


def script_from_storyboard(text: str, title: str = "") -> Script:
    """Parse '### Scene N: Heading (0:00-0:45)' blocks with '**Visual:** ...' and '**Narrator:** "..."'.
    The Visual note becomes the scene's brief, which the shot director follows."""
    blocks = re.split(r"(?im)^\s*#{1,4}\s*Scene\s*\d+\s*[:.\-\u2013\u2014]?\s*", text)[1:]
    scenes: List[Scene] = []
    for block in blocks:
        head, _, body = block.partition("\n")
        heading = re.sub(r"\(\s*\d+:\d+\s*[\u2013\u2014-]\s*\d+:\d+\s*\)", "", head).replace("**", "").strip(" -:\u2013")
        parts = {"visual": "", "narrat": ""}
        marks = list(_MARKER.finditer(body))
        for k, m in enumerate(marks):
            end = marks[k + 1].start() if k + 1 < len(marks) else len(body)
            key = "narrat" if m.group(1).lower().startswith("narrat") else "visual"
            parts[key] += body[m.end():end]
        narration = _clean_narration(parts["narrat"] or ("" if marks else body))
        if not narration:
            continue
        brief = re.sub(r"\s+", " ", parts["visual"].replace("**", "")).strip()
        kws = extract_keywords(brief + " " + narration)
        scenes.append(Scene(heading, narration, kws, brief=brief))
    if not scenes:
        raise ValueError("No scenes with narration were found in the storyboard text.")
    return Script(title=title or scenes[0].heading or "My Video", scenes=scenes)


def script_from_text(text: str, n: int, title: str = "") -> Script:
    """Turn your own prose into n scenes (sentences are grouped by length).
    A storyboard ('### Scene 1: ...' with Visual / Narrator parts) keeps its own scenes and visual notes."""
    if _STORYBOARD.search(text):
        return script_from_storyboard(text, title)
    dialogue = parse_dialogue(text)
    if dialogue:
        n = max(1, min(n, len(dialogue)))
        groups: List[List[Tuple[str, str]]] = [[] for _ in range(n)]
        for i, line in enumerate(dialogue):
            groups[min(i * n // len(dialogue), n - 1)].append(line)
        scenes = []
        for group in (g for g in groups if g):
            narration = "\n".join(f"{speaker}: {words}" for speaker, words in group)
            kws = extract_keywords(" ".join(words for _, words in group))
            heading = " ".join(w.capitalize() for w in kws[:2]) if kws else ""
            scenes.append(Scene(heading, narration, kws))
        return Script(title=title or (scenes[0].heading or "Conversation"), scenes=scenes)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [s for s in re.split(r"(?<=[.!?።])\s+|(?<=[。！？])", text) if s.strip()]
    if not sentences:
        raise ValueError("The text is empty.")
    n = max(1, min(n, len(sentences)))
    total = sum(len(s) for s in sentences)
    groups: List[List[str]] = [[] for _ in range(n)]
    acc, gi = 0, 0
    for s in sentences:
        groups[min(gi, n - 1)].append(s)
        acc += len(s)
        if acc >= total * (gi + 1) / n and gi < n - 1:
            gi += 1
    groups = [g for g in groups if g]
    scenes = []
    for g in groups:
        narration = " ".join(g)
        kws = extract_keywords(narration)
        heading = " ".join(w.capitalize() for w in kws[:2]) if kws else ""
        scenes.append(Scene(heading, narration, kws))
    return Script(title=title or (scenes[0].heading or "My Video"), scenes=scenes)


def assign_scene_visuals(script: Script) -> None:
    """Choose an animated illustration for scenes that do not specify one."""
    for sc in script.scenes:
        if sc.visual is not None:
            kind = sc.visual.get("type")
            if not isinstance(kind, str) or kind not in MOTIFS:
                raise ValueError(f"Unknown animated visual type in scene '{sc.heading}': {kind!r}")
            continue

        text = " ".join((sc.heading, sc.narration, *sc.keywords)).lower()
        if re.search(r"\b(study|studying|exam|tired|late night|deadline)\b", text):
            kind = "student_night"
        elif re.search(r"\b(students?|school|classroom|homework|education|learning)\b", text):
            kind = "school_walk"
        elif re.search(r"\b(neural network|machine learning|artificial intelligence|ai|algorithm|data model)\b", text):
            kind = "neural_network"
        elif re.search(r"\b(step|process|workflow|first|next|then|method)\b", text):
            kind = "flow"
        elif re.search(r"\b(balance|ethic|responsible|human judgment|fairness)\b", text):
            kind = "balance"
        elif re.search(r"\b(future|tomorrow|opportunity|possibility)\b", text):
            kind = "future"
        elif re.search(r"\b(chat|conversation|assistant|question|answer)\b", text):
            kind = "chat"
        else:
            kind = "cards"

        items = sc.keywords[:4] or extract_keywords(sc.narration, 4) or ["Key idea"]
        icon_words = {
            "health": "health", "medical": "health", "doctor": "health", "school": "book",
            "education": "book", "study": "book", "farm": "farm", "agriculture": "farm",
            "security": "lock", "privacy": "lock", "phone": "phone", "technology": "computer",
            "computer": "computer", "data": "chart", "growth": "chart", "people": "people",
            "community": "people", "world": "globe", "planet": "globe",
        }
        if kind in {"neural_network", "balance"}:
            visual_items = [word.title() for word in items[:3]]
            if kind == "balance" and len(visual_items) < 2:
                visual_items = ["Human judgment", "AI"]
        elif kind == "chat":
            visual_items = [
                ["user", f"What should I know about {items[0]}?"],
                ["ai", sc.narration],
            ]
        elif kind == "flow":
            visual_items = [word.title() for word in items[:4]]
        else:
            visual_items = [{"label": word.title(), "icon": icon_words.get(word.lower(), "bulb")}
                            for word in items[:4]]
        sc.visual = {"type": kind, "items": visual_items}


def resolve_llm(cfg: Config) -> str:
    provider = cfg.llm
    if provider == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif ollama_available():
            provider = "ollama"
        else:
            provider = "template"
    return provider


def make_llm_ask(cfg: Config) -> Optional[Callable[[str], str]]:
    """Return a prompt -> text function for the shot director, or None when no LLM is available."""
    provider = resolve_llm(cfg)
    if provider == "template":
        return None
    fn = {"anthropic": llm_anthropic, "openai": llm_openai, "ollama": llm_ollama}[provider]

    def ask(prompt: str) -> str:
        last: Optional[Exception] = None
        for attempt in range(2):
            try:
                return fn(prompt, cfg)
            except Exception as exc:
                last = exc
                time.sleep(1.5)
        raise RuntimeError(str(last))
    return ask


def generate_script(topic: str, cfg: Config) -> Script:
    provider = resolve_llm(cfg)
    if provider == "template":
        log("[script] No LLM configured -> using the generic offline template. For real content set "
            "ANTHROPIC_API_KEY / OPENAI_API_KEY, run Ollama, or pass --text / --script.")
        return template_script(topic, cfg.scenes)
    fn = {"anthropic": llm_anthropic, "openai": llm_openai, "ollama": llm_ollama}[provider]
    log(f"[script] Asking LLM provider '{provider}' ...")
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            data = parse_llm_json(fn(build_llm_prompt(topic, cfg), cfg))
            script = Script.from_json(data)
            for s in script.scenes:
                if not s.keywords:
                    s.keywords = extract_keywords(s.narration) or [topic]
            return script
        except Exception as e:  # network, auth, bad JSON ...
            last_err = e
            log(f"[script] attempt {attempt + 1} failed: {e}")
            time.sleep(1.5)
    log(f"[script] LLM failed ({last_err}); falling back to the offline template.")
    return template_script(topic, cfg.scenes)


# --------------------------------------------------------------------------------------
# 2. TEXT-TO-SPEECH
# --------------------------------------------------------------------------------------
def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
        ch = w.getnchannels()
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return data.reshape(-1, ch).mean(axis=1) if ch > 1 else data


def write_wav(path: Path, data: np.ndarray) -> None:
    pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def to_wav(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(dst)])


class TTS:
    ORDER = ["edge", "gtts", "pyttsx3", "espeak", "say", "none"]

    def __init__(self, cfg: Config, tmp: Path):
        self.cfg, self.tmp = cfg, tmp
        self.chain = (["espeak"] if cfg.lang == "am" else self.ORDER[:]) if cfg.tts == "auto" else [cfg.tts]
        self.pinned: Optional[str] = None
        self.counter = 0
        self.laugh_cache: dict = {}

    # ---- individual back-ends: each writes some audio file and returns its path ----
    def _edge(self, text: str, out: Path, voice: Optional[str] = None,
              pitch: Optional[str] = None) -> Path:
        import asyncio
        import edge_tts  # type: ignore
        voice = voice or self.cfg.voice or EDGE_VOICES.get(self.cfg.lang, "en-US-AriaNeural")
        rate = f"{int(round((self.cfg.speech_rate - 1) * 100)):+d}%"
        p = out.with_suffix(".mp3")

        async def go():
            await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch or self.cfg.voice_pitch).save(str(p))
        asyncio.run(go())
        return p

    def _gtts(self, text: str, out: Path) -> Path:
        from gtts import gTTS  # type: ignore
        p = out.with_suffix(".mp3")
        gTTS(text=text, lang=self.cfg.lang).save(str(p))
        return p

    def _pyttsx3(self, text: str, out: Path) -> Path:
        import pyttsx3  # type: ignore
        engine = pyttsx3.init()
        engine.setProperty("rate", int(175 * self.cfg.speech_rate))
        if self.cfg.voice:
            engine.setProperty("voice", self.cfg.voice)
        p = out.with_suffix(".wav")
        engine.save_to_file(text, str(p))
        engine.runAndWait()
        if not p.exists() or p.stat().st_size < 100:
            raise RuntimeError("pyttsx3 produced no audio")
        return p

    def _espeak(self, text: str, out: Path) -> Path:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            raise RuntimeError("eSpeak NG is required for offline Amharic speech; install it with "
                               "'sudo apt install espeak-ng'.")
        p = out.with_suffix(".wav")
        subprocess.run([exe, "-v", self.cfg.voice or self.cfg.lang, "-s", str(int(165 * self.cfg.speech_rate)),
                        "-w", str(p), text], check=True, capture_output=True)
        return p

    def _say(self, text: str, out: Path) -> Path:
        exe = shutil.which("say")
        if not exe:
            raise RuntimeError("macOS 'say' not available")
        p = out.with_suffix(".aiff")
        cmd = [exe, "-r", str(int(180 * self.cfg.speech_rate)), "-o", str(p)]
        if self.cfg.voice:
            cmd += ["-v", self.cfg.voice]
        subprocess.run(cmd + [text], check=True, capture_output=True)
        return p

    def _tone(self, text: str, out: Path) -> Path:
        """Synthetic 'speech-like' audio. Used for self-tests and as a placeholder voice."""
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        parts = []
        for _ in text.split():
            dur = 0.22 + rng.random() * 0.12
            t = np.arange(int(dur * SAMPLE_RATE)) / SAMPLE_RATE
            f0 = rng.uniform(110, 210)
            wave_ = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3))
            env = np.sin(np.pi * t / dur) ** 2
            parts.append((wave_ * env * 0.25).astype(np.float32))
            parts.append(np.zeros(int(0.06 * SAMPLE_RATE), dtype=np.float32))
        p = out.with_suffix(".wav")
        write_wav(p, np.concatenate(parts) if parts else np.zeros(100, dtype=np.float32))
        return p

    def synth(self, text: str) -> Tuple[Optional[np.ndarray], float]:
        """Synthesize narration or labeled dialogue into one audio segment."""
        dialogue = parse_dialogue(text)
        if dialogue:
            if self.cfg.lang != "am":
                raise ValueError("Labeled multi-speaker dialogue currently supports Amharic only.")
            if self.cfg.tts == "none":
                duration = sum(max(1.5, len(words.split()) / (2.6 * self.cfg.speech_rate))
                               for _, words in dialogue)
                return None, duration + 0.25 * (len(dialogue) - 1)
            if self.cfg.tts != "edge":
                raise ValueError(
                    "Labeled Amharic dialogue needs the Natural neural voice (online); "
                    "offline eSpeak NG provides only one speaker voice."
                )
            parts = []
            for index, (speaker, words) in enumerate(dialogue):
                voices = amharic_dialogue_voices(speaker)
                for kind, content in dialogue_speech_parts(words):
                    if kind == "laugh":
                        laughs = [self._load_laugh_recording(key)
                                  for key in amharic_dialogue_laugh_keys(speaker)]
                        length = max(map(len, laughs))
                        mixed = np.zeros(length, dtype=np.float32)
                        for samples in laughs:
                            mixed[:len(samples)] += samples / len(laughs)
                        parts.append(mixed)
                        continue
                    utterances = []
                    for voice, pitch in voices:
                        samples, _duration = self._synth_single(content, voice=voice, pitch=pitch)
                        if samples is None:
                            raise RuntimeError(f"No speech audio was produced for dialogue speaker '{speaker}'.")
                        utterances.append(samples)
                    if len(utterances) == 1:
                        parts.append(utterances[0])
                    else:
                        length = max(map(len, utterances))
                        mixed = np.zeros(length, dtype=np.float32)
                        for samples in utterances:
                            mixed[:len(samples)] += samples / len(utterances)
                        parts.append(mixed)
                if index + 1 < len(dialogue):
                    parts.append(np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32))
            audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            return audio, len(audio) / SAMPLE_RATE
        return self._synth_single(text)

    def _synth_single(self, text: str, voice: Optional[str] = None,
                      pitch: Optional[str] = None) -> Tuple[Optional[np.ndarray], float]:
        """Synthesize one utterance, optionally overriding the neural voice."""
        self.counter += 1
        out = self.tmp / f"tts_{self.counter:03d}"
        chain = [self.pinned] if self.pinned else self.chain
        for name in chain:
            if name == "none":
                break
            try:
                backend = getattr(self, "_" + name)
                src = backend(text, out, voice=voice, pitch=pitch) if name == "edge" else backend(text, out)
                wav = out.with_suffix(".norm.wav")
                to_wav(src, wav)
                data = read_wav(wav)
                if len(data) < SAMPLE_RATE * 0.2:
                    raise RuntimeError("audio too short")
                peak = float(np.max(np.abs(data)))
                if peak > 0:
                    data = data * (0.9 / peak)
                if self.pinned is None:
                    log(f"[voice] using TTS back-end: {name}")
                    self.pinned = name
                return data.astype(np.float32), len(data) / SAMPLE_RATE
            except Exception as e:
                short = str(e).strip().splitlines()[0][:140] if str(e).strip() else type(e).__name__
                log(f"[voice] back-end '{name}' unavailable: {short}")
                if self.cfg.lang == "am" and name == "espeak":
                    raise RuntimeError(f"Offline Amharic speech failed: {short}") from e
        if self.cfg.lang == "am" and self.cfg.tts != "none":
            raise RuntimeError(
                "Amharic narration could not be synthesized. Install eSpeak NG for offline speech, "
                "or install edge-tts and use --tts edge for the more natural online Amharic voice."
            )
        if self.pinned is None:
            log("[voice] no TTS back-end worked -> silent video with estimated timing. "
                "Install one (pip install edge-tts) - see README.")
            self.pinned = "none"
            self.chain = ["none"]
        est = max(1.5, len(text.split()) / (2.6 * self.cfg.speech_rate))
        return None, est

    def _load_laugh_recording(self, speaker: str) -> np.ndarray:
        if speaker in self.laugh_cache:
            return self.laugh_cache[speaker]
        laugh_dir = Path(self.cfg.laugh_dir) if self.cfg.laugh_dir else (
            Path(__file__).resolve().parent / "assets" / "laughs")
        source = laugh_dir / f"{speaker}.wav"
        if not source.is_file():
            raise FileNotFoundError(
                f"Real {speaker} laughter recording is missing: {source}. "
                "Add a short WAV recording for each speaker under the laugh folder.")
        normalized = self.tmp / f"laugh_{speaker}.wav"
        to_wav(source, normalized)
        samples = read_wav(normalized)
        if len(samples) < int(0.15 * SAMPLE_RATE):
            raise ValueError(f"Laughter recording is too short or empty: {source}")
        peak = float(np.max(np.abs(samples)))
        if peak == 0:
            raise ValueError(f"Laughter recording contains no audible sound: {source}")
        samples = (samples * (0.8 / peak)).astype(np.float32)
        self.laugh_cache[speaker] = samples
        return samples


def amharic_dialogue_voices(speaker: str) -> List[Tuple[str, str]]:
    label = re.sub(r"[\s_-]+", " ", speaker.casefold()).strip()
    role = _AMHARIC_SPEAKERS.get(label)
    if role == "male":
        return [("am-ET-AmehaNeural", "+0Hz")]
    if role == "female":
        return [("am-ET-MekdesNeural", "+0Hz")]
    if role == "child":
        return [("am-ET-MekdesNeural", "+8Hz")]
    if role == "all":
        return [("am-ET-AmehaNeural", "+0Hz"), ("am-ET-MekdesNeural", "+0Hz"),
                ("am-ET-MekdesNeural", "+8Hz")]
    raise ValueError(
        f"Unknown Amharic dialogue speaker '{speaker}'. Use Husband/Father, Wife/Mother, "
        "Child/Helen, or All/Everyone labels."
    )


def amharic_dialogue_laugh_keys(speaker: str) -> List[str]:
    label = re.sub(r"[\s_-]+", " ", speaker.casefold()).strip()
    role = _AMHARIC_SPEAKERS.get(label)
    if role == "male":
        return ["father"]
    if role == "female":
        return ["mother"]
    if role == "child":
        return ["helen"]
    if role == "all":
        return ["father", "mother", "helen"]
    raise ValueError(
        f"Unknown Amharic dialogue speaker '{speaker}'. Use Husband/Father, Wife/Mother, "
        "Child/Helen, or All/Everyone labels."
    )


# --------------------------------------------------------------------------------------
# 3. VISUALS
# --------------------------------------------------------------------------------------
def procedural_background(w: int, h: int, theme: dict, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    pal = [np.array(c, dtype=np.float32) for c in theme["palette"]]
    accent = np.array(theme["accent"], dtype=np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tt = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
    tt = (tt - tt.min()) / max(1e-6, tt.max() - tt.min())
    stops = np.linspace(0, 1, len(pal))
    arr = np.stack([np.interp(tt, stops, [p[c] for p in pal]) for c in range(3)], axis=-1)
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    # soft glowing blobs (drawn small, blurred, upscaled -> cheap)
    sw, sh = max(8, w // 4), max(8, h // 4)
    glow = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    d = ImageDraw.Draw(glow)
    for _ in range(int(rng.integers(6, 10))):
        cx, cy = rng.uniform(0, sw), rng.uniform(0, sh)
        r = rng.uniform(0.10, 0.32) * min(sw, sh)
        col = accent if rng.random() < 0.4 else pal[int(rng.integers(0, len(pal)))] * 1.4
        col = tuple(int(min(255, c)) for c in col)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (int(rng.integers(55, 115)),))
    glow = glow.filter(ImageFilter.GaussianBlur(sw * 0.07)).resize((w, h), BICUBIC)
    base = Image.alpha_composite(base, glow)

    # thin geometric accents: rings + dot grid
    over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for _ in range(2):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r0 = rng.uniform(0.08, 0.2) * min(w, h)
        for k in range(5):
            r = r0 + k * 0.045 * min(w, h)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, 26), width=max(1, w // 640))
    gx, gy = rng.uniform(0.05, 0.6) * w, rng.uniform(0.05, 0.6) * h
    step = max(10, int(min(w, h) * 0.035))
    for i in range(9):
        for j in range(6):
            x, y = gx + i * step, gy + j * step
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255, 50))
    base = Image.alpha_composite(base, over).convert("RGB")

    grain = rng.normal(0, 2.2, (h, w, 1)).astype(np.float32)
    return Image.fromarray(np.clip(np.asarray(base, dtype=np.float32) + grain, 0, 255).astype(np.uint8))


def cover_fit(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.convert("RGB")
    s = max(w / img.width, h / img.height)
    img = img.resize((max(w, int(img.width * s + 0.5)), max(h, int(img.height * s + 0.5))), LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def shade_for_text(img: Image.Image, darken: float) -> Image.Image:
    """Darken (for photos) and add a bottom gradient so captions stay legible."""
    arr = np.asarray(img, dtype=np.float32) * darken
    h = arr.shape[0]
    y = np.linspace(0, 1, h, dtype=np.float32)
    k = np.clip((y - 0.5) / 0.5, 0, 1)
    arr *= (1 - 0.5 * (k * k * (3 - 2 * k)))[:, None, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def download(url: str, dest: Path, headers: Optional[dict] = None, timeout: int = 60) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    if dest.stat().st_size < 1000:
        raise RuntimeError("downloaded file too small")
    return dest


class VisualProvider:
    def __init__(self, cfg: Config, cache: Path):
        self.cfg, self.cache = cfg, cache
        self.cache.mkdir(parents=True, exist_ok=True)
        mode = cfg.images
        if mode == "auto":
            mode = "local" if cfg.media_dir else ("pexels" if os.getenv("PEXELS_API_KEY") else "procedural")
        self.mode = mode
        self.theme = THEMES[cfg.theme]
        self.bw, self.bh = int(cfg.width * 1.15), int(cfg.height * 1.15)  # oversize for Ken Burns
        self.local_files: List[Path] = []
        if mode == "local":
            exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            self.local_files = sorted(p for p in Path(cfg.media_dir or ".").rglob("*") if p.suffix.lower() in exts)
            if not self.local_files:
                log("[visuals] --media-dir has no images -> procedural backgrounds")
                self.mode = "procedural"
        log(f"[visuals] mode: {self.mode}")

    def _local(self, idx: int, sc: Scene) -> Path:
        for kw in sc.keywords:
            for p in self.local_files:
                if kw.lower() in p.stem.lower():
                    return p
        return self.local_files[idx % len(self.local_files)]

    def _pexels(self, idx: int, sc: Scene) -> Path:
        key = os.environ["PEXELS_API_KEY"]
        query = " ".join(sc.keywords[:3]) or sc.heading
        orient = "landscape" if self.cfg.width >= self.cfg.height else "portrait"
        url = "https://api.pexels.com/v1/search?" + urllib.parse.urlencode(
            {"query": query, "orientation": orient, "per_page": 8})
        data = http_json(url, None, {"Authorization": key, "User-Agent": USER_AGENT}, timeout=30)
        photos = data.get("photos", [])
        if not photos:
            raise RuntimeError(f"no Pexels results for '{query}'")
        photo = photos[(idx + self.cfg.seed) % len(photos)]
        dest = self.cache / f"pexels_{photo['id']}.jpg"
        return dest if dest.exists() else download(photo["src"].get("large2x") or photo["src"]["large"], dest)

    def _pollinations(self, idx: int, sc: Scene) -> Path:
        prompt = ", ".join(sc.keywords[:4]) or sc.heading
        prompt += ", cinematic lighting, high detail, no text"
        h = hashlib.md5(f"{prompt}{self.cfg.seed}{idx}{self.bw}".encode()).hexdigest()[:12]
        dest = self.cache / f"poll_{h}.jpg"
        if dest.exists():
            return dest
        url = (f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt)}"
               f"?width={min(self.bw, 1920)}&height={min(self.bh, 1920)}&nologo=true&seed={self.cfg.seed + idx}")
        return download(url, dest, timeout=120)

    def background(self, idx: int, sc: Scene) -> Image.Image:
        if self.mode != "procedural":
            try:
                path = getattr(self, "_" + self.mode)(idx, sc)
                return shade_for_text(cover_fit(Image.open(path), self.bw, self.bh), 0.68)
            except Exception as e:
                log(f"[visuals] scene {idx + 1}: {self.mode} failed ({str(e)[:100]}); using procedural art")
        seed = zlib.crc32(f"{sc.heading}|{idx}|{self.cfg.seed}".encode())
        return shade_for_text(procedural_background(self.bw, self.bh, self.theme, seed), 1.0)


# --------------------------------------------------------------------------------------
# Typography helpers
# --------------------------------------------------------------------------------------
_FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
              str(Path.home() / ".local/share/fonts"), "/Library/Fonts", "/System/Library/Fonts",
              "/System/Library/Fonts/Supplemental", "C:/Windows/Fonts"]
_PREFERRED = ["segoeuib", "arialbd", "Arial Bold", "OpenSans", "DejaVuSans-Bold", "LiberationSans-Bold",
              "NotoSans-Bold", "Inter", "Roboto-Bold", "DMSans", "Helvetica", "Arial", "DejaVuSans"]
_PREFERRED_ETHIOPIC = ["NotoSansEthiopic-Bold", "NotoSansEthiopic-Regular",
                       "NotoSerifEthiopic-Bold", "NotoSerifEthiopic-Regular"]
_font_path_cache: dict = {}


def find_font_path(user_font: Optional[str], lang: str = "en") -> Optional[str]:
    if user_font:
        if Path(user_font).exists():
            return user_font
        log(f"[font] '{user_font}' not found, searching system fonts")
    font_key = "am" if lang == "am" else "default"
    if font_key in _font_path_cache:
        return _font_path_cache[font_key]
    files: List[Path] = []
    for d in _FONT_DIRS:
        dp = Path(d)
        if dp.exists():
            for ext in ("*.ttf", "*.otf", "*.ttc"):
                files.extend(dp.rglob(ext))
    found = None
    preferred = _PREFERRED_ETHIOPIC + _PREFERRED if lang == "am" else _PREFERRED
    for pref in preferred:
        for f in files:
            if pref.lower() in f.name.lower() and "italic" not in f.name.lower():
                found = str(f)
                break
        if found:
            break
    selected = found or (str(files[0]) if files else None)
    _font_path_cache[font_key] = selected
    if lang == "am" and (not selected or "ethiopic" not in Path(selected).name.lower()):
        log("[font] no Ethiopic font found; install Noto Sans Ethiopic for readable Amharic text")
    return selected


def load_font(path: Optional[str], size: int) -> ImageFont.ImageFont:
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def wrap_text(text: str, font, max_w: int) -> List[str]:
    meas = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if meas.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def text_layer(lines: List[str], font, fill=(255, 255, 255), pad=0, box=None, radius=0,
               align="left", accent=None, shadow=True, spacing=0.28) -> Image.Image:
    meas = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    asc, desc = font.getmetrics() if hasattr(font, "getmetrics") else (font.size, 0)
    lh = int((asc + desc) * (1 + spacing))
    tw = int(max(meas.textlength(l, font=font) for l in lines)) + 2
    th = lh * len(lines)
    bar = int(font.size * 0.28) if accent else 0
    gap = int(font.size * 0.45) if accent else 0
    W, H = tw + 2 * pad + bar + gap, th + 2 * pad
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if box:
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=radius, fill=box)
    if accent:
        d.rounded_rectangle([pad, pad + 4, pad + bar, H - pad - 4], radius=bar // 2, fill=accent + (255,))
    x0 = pad + bar + gap
    for i, line in enumerate(lines):
        lw = meas.textlength(line, font=font)
        x = x0 + ((tw - lw) / 2 if align == "center" else 0)
        y = pad + i * lh
        if shadow:
            d.text((x + 2, y + 3), line, font=font, fill=(0, 0, 0, 150))
        d.text((x, y), line, font=font, fill=fill + (255,))
    return layer


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def smooth(x: float) -> float:
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_out(x: float) -> float:
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def fade_layer(layer: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return layer
    out = layer.copy()
    out.putalpha(layer.getchannel("A").point(lambda v: int(v * a)))
    return out


# --------------------------------------------------------------------------------------
# 4. RENDERER
# --------------------------------------------------------------------------------------
def split_captions(text: str, max_words: int = 7) -> List[str]:
    sentences = [s for s in re.split(r"(?<=[.!?;:።])\s+|(?<=[。！？])", text.strip()) if s.strip()]
    chunks: List[str] = []
    for s in sentences:
        words = s.split()
        n = max(1, math.ceil(len(words) / max_words))
        per = math.ceil(len(words) / n)
        for i in range(0, len(words), per):
            chunks.append(" ".join(words[i:i + per]))
    return chunks or [text]


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


class Renderer:
    def __init__(self, cfg: Config, script: Script):
        self.cfg, self.script = cfg, script
        self.W, self.H = cfg.width, cfg.height
        base = min(self.W, self.H)
        self.base = base
        self.accent = THEMES[cfg.theme]["accent"]
        self.font_path = find_font_path(cfg.font, cfg.lang)
        self.f_title = load_font(self.font_path, int(base * 0.095))
        self.f_head = load_font(self.font_path, int(base * 0.058))
        self.f_cap = load_font(self.font_path, int(base * 0.047))
        self.margin = int(base * 0.06)
        self.total = script.scenes[-1].start + script.scenes[-1].duration
        self._head_layers: dict = {}
        self._cap_layers: dict = {}
        self.shade = real_video.caption_shade(self.W, self.H)
        rng = random.Random(cfg.seed)
        self.motion = []
        for i in range(len(script.scenes)):
            zoom_in = i % 2 == 0
            z0, z1 = (1.0, 1.12) if zoom_in else (1.12, 1.0)
            self.motion.append((z0, z1, rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85),
                                rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)))

    # ---- cached text layers --------------------------------------------------------
    def head_layer(self, i: int) -> Image.Image:
        if i not in self._head_layers:
            sc = self.script.scenes[i]
            if i == 0:
                lines = wrap_text(self.script.title, self.f_title, int(self.W * 0.82))
                layer = text_layer(lines, self.f_title, align="center", spacing=0.2)
                # accent underline
                ul = Image.new("RGBA", (layer.width, int(self.base * 0.012) + 14), (0, 0, 0, 0))
                ImageDraw.Draw(ul).rounded_rectangle(
                    [layer.width // 2 - int(self.base * 0.1), 6, layer.width // 2 + int(self.base * 0.1),
                     6 + int(self.base * 0.012)], radius=4, fill=self.accent + (255,))
                canvas = Image.new("RGBA", (layer.width, layer.height + ul.height), (0, 0, 0, 0))
                canvas.paste(layer, (0, 0))
                canvas.paste(ul, (0, layer.height))
                layer = canvas
            elif sc.heading:
                lines = wrap_text(sc.heading, self.f_head, int(self.W * 0.8))
                layer = text_layer(lines, self.f_head, pad=int(self.base * 0.022), box=(0, 0, 0, 120),
                                   radius=int(self.base * 0.02), accent=self.accent)
            else:
                layer = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            self._head_layers[i] = layer
        return self._head_layers[i]

    def cap_layer(self, key: Tuple[int, int], text: str) -> Image.Image:
        if key not in self._cap_layers:
            lines = wrap_text(text, self.f_cap, int(self.W * 0.84))
            self._cap_layers[key] = text_layer(lines, self.f_cap, pad=int(self.base * 0.022),
                                               box=(0, 0, 0, 150), radius=int(self.base * 0.025),
                                               align="center", shadow=False, spacing=0.22)
        return self._cap_layers[key]

    # ---- frames ----------------------------------------------------------------------
    def scene_index(self, t: float) -> int:
        for i, sc in enumerate(self.script.scenes):
            if t < sc.start + sc.duration:
                return i
        return len(self.script.scenes) - 1

    def scene_frame(self, i: int, t: float) -> Image.Image:
        sc = self.script.scenes[i]
        tr = self.cfg.transition
        local = t - sc.start + (tr if i > 0 else 0.0)
        if sc.clip is not None:                      # REAL footage replaces background + illustrations
            frame = real_video.apply_shade(sc.clip.frame(int(local * self.cfg.fps)), self.shade)
            visual = None
        else:
            p = clamp01(local / (sc.duration + tr))
            z0, z1, fx0, fx1, fy0, fy1 = self.motion[i]
            z = z0 + (z1 - z0) * p
            bw, bh = sc.bg.size
            cw, ch = bw / z, bh / z
            fx, fy = fx0 + (fx1 - fx0) * p, fy0 + (fy1 - fy0) * p
            x0, y0 = (bw - cw) * fx, (bh - ch) * fy
            frame = sc.bg.resize((self.W, self.H), BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
            visual = sc.visual
        if visual:
            overlay_w = min(int(self.W * 0.92), int(self.H * 1.7))
            overlay_h = max(1, int(overlay_w * DESIGN_H / DESIGN_W))
            overlay = Image.new("RGBA", (overlay_w, overlay_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            scale = overlay_w / DESIGN_W
            stage = Stage(draw, scale, lambda size: load_font(self.font_path, size))
            local_t = max(0.0, t - sc.start)
            reveal = [max(0.0, cs - sc.start) for cs, _, _ in sc.captions]
            MOTIFS[visual["type"]](stage, local_t, sc.duration, reveal,
                                   THEMES[self.cfg.theme], visual)
            frame_rgba = frame.convert("RGBA")
            frame_rgba.alpha_composite(
                overlay, dest=((self.W - overlay_w) // 2, (self.H - overlay_h) // 2))
            frame = frame_rgba.convert("RGB")

        layer = self.head_layer(i)
        a = ease_out(local / 0.65)
        lw, lh = layer.size
        if i == 0:
            x, y = (self.W - lw) // 2, int(self.H * 0.40 - lh / 2)
        else:
            x, y = self.margin, self.margin
        y += int((1 - a) * self.base * 0.035)
        if a > 0.01:
            faded = fade_layer(layer, a)
            frame.paste(faded, (x, y), faded)
        return frame

    def frame_at(self, t: float) -> Image.Image:
        cfg, scenes = self.cfg, self.script.scenes
        i = self.scene_index(t)
        sc = scenes[i]
        for earlier in scenes[:i]:                   # free finished footage streams
            if earlier.clip is not None:
                earlier.clip.close()
        frame = self.scene_frame(i, t)
        end = sc.start + sc.duration
        if i < len(scenes) - 1 and t > end - cfg.transition:
            alpha = smooth((t - (end - cfg.transition)) / cfg.transition)
            frame = Image.blend(frame, self.scene_frame(i + 1, t), alpha)

        if cfg.captions:
            for si, s in enumerate(scenes):
                for ci, (cs, ce, txt) in enumerate(s.captions):
                    if cs <= t < ce:
                        layer = fade_layer(self.cap_layer((si, ci), txt), smooth((t - cs) / 0.18))
                        x = (self.W - layer.width) // 2
                        y = int(self.H * 0.90) - layer.height
                        frame.paste(layer, (x, y), layer)
                        break

        if cfg.progress_bar:
            d = ImageDraw.Draw(frame)
            d.rectangle([0, self.H - 6, int(self.W * t / self.total), self.H], fill=self.accent)

        fade_in, fade_out = clamp01(t / 0.5), clamp01((self.total - t) / 0.9)
        k = min(fade_in, fade_out)
        if k < 1.0:
            frame = Image.blend(Image.new("RGB", frame.size, (0, 0, 0)), frame, smooth(k))
        return frame


# --------------------------------------------------------------------------------------
# 5. PIPELINE
# --------------------------------------------------------------------------------------
def probe_info(path: Path) -> str:
    proc = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return proc.stderr


def generate_video(cfg: Config, script: Script, output: Path,
                   progress_callback: Optional[Callable[[str], None]] = None) -> Path:
    def report(message: str) -> None:
        if progress_callback:
            progress_callback(message)

    t_start = time.time()
    assign_scene_visuals(script)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(cfg.workdir) if cfg.workdir else Path(tempfile.mkdtemp(prefix="aivideo_"))
    work.mkdir(parents=True, exist_ok=True)
    cache = Path.home() / ".cache" / "ai_video_generator"
    try:
        # ---- voice-over ----
        report("Creating narration audio...")
        tts = TTS(cfg, work)
        log(f"[voice] synthesising narration for {len(script.scenes)} scenes ...")
        for sc in script.scenes:
            sc.audio, sc.audio_dur = tts.synth(sc.narration)

        # ---- timeline ----
        t = 0.0
        for sc in script.scenes:
            sc.start = t
            sc.duration = max(cfg.min_scene, cfg.lead + sc.audio_dur + cfg.tail)
            t += sc.duration
        total = t
        log(f"[plan] total video length: {total:.1f}s ({len(script.scenes)} scenes)")

        # ---- captions (global times, proportional to characters) + master audio ----
        master = np.zeros(int(math.ceil(total * SAMPLE_RATE)) + SAMPLE_RATE, dtype=np.float32)
        srt_lines = []
        for sc in script.scenes:
            chunks = split_captions(sc.narration)
            weights = np.array([max(1, len(c)) for c in chunks], dtype=np.float64)
            cum = np.concatenate([[0], np.cumsum(weights)]) / weights.sum()
            t0 = sc.start + cfg.lead
            sc.captions = [(t0 + cum[k] * sc.audio_dur, t0 + cum[k + 1] * sc.audio_dur, c)
                           for k, c in enumerate(chunks)]
            for cs, ce, c in sc.captions:
                srt_lines.append((cs, ce, c))
            if sc.audio is not None:
                a0 = int(t0 * SAMPLE_RATE)
                master[a0:a0 + len(sc.audio)] += sc.audio
        voice_wav = work / "voice_track.wav"
        write_wav(voice_wav, master[:int(math.ceil(total * SAMPLE_RATE))])

        srt_path = output.with_suffix(".srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            for n, (cs, ce, c) in enumerate(srt_lines, 1):
                f.write(f"{n}\n{srt_time(cs)} --> {srt_time(ce)}\n{c}\n\n")

        # ---- real footage (optional): director plans shots, provider supplies moving clips ----
        if cfg.clips.enabled:
            cfg.clips.seed = cfg.seed
            cfg.clips.media_dir = cfg.clips.media_dir or cfg.media_dir
            cfg.clips.cache_dir = cache / "clips"
            infos = [dict(heading=sc.heading, narration=sc.narration, keywords=sc.keywords, brief=sc.brief,
                          clip_seconds=sc.duration + (cfg.transition if i > 0 else 0.0) + 0.1)
                     for i, sc in enumerate(script.scenes)]
            clip_paths = real_video.prepare_scene_clips(
                script.title, infos, cfg.width, cfg.height, cfg.fps, cfg.clips, make_llm_ask(cfg),
                extract_keywords, FFMPEG, work, output.with_suffix(".shots.json"), log, report)
            if clip_paths is None:                     # --dry-run: plan only, nothing rendered
                report("Shot plan saved (dry run).")
                return output
            for sc, path in zip(script.scenes, clip_paths):
                if path is not None:
                    sc.clip = real_video.ClipReader(FFMPEG, path, cfg.width, cfg.height, cfg.fps)

        # ---- visuals (backgrounds + illustrations for scenes without real footage) ----
        report("Preparing animated scene illustrations...")
        vis = VisualProvider(cfg, cache)
        for i, sc in enumerate(script.scenes):
            if sc.clip is not None:
                continue
            log(f"[visuals] scene {i + 1}/{len(script.scenes)}: {sc.heading or sc.narration[:30]}")
            sc.bg = vis.background(i, sc)

        # ---- render + encode ----
        renderer = Renderer(cfg, script)
        nframes = int(math.ceil(total * cfg.fps))
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{cfg.width}x{cfg.height}", "-r", str(cfg.fps), "-i", "-", "-i", str(voice_wav)]
        if cfg.music and Path(cfg.music).exists():
            norm = ":normalize=0" if ffmpeg_has_amix_normalize() else ""
            fo = max(0.0, total - 2.0)
            fc = (f"[1:a]asplit=2[v1][v2];"
                  f"[2:a]volume={cfg.music_volume},afade=t=in:d=1.5,afade=t=out:st={fo:.2f}:d=2[m];"
                  f"[m][v2]sidechaincompress=threshold=0.02:ratio=10:attack=20:release=500[duck];"
                  f"[v1][duck]amix=inputs=2:duration=first{norm}[a]")
            cmd += ["-stream_loop", "-1", "-i", str(cfg.music), "-filter_complex", fc,
                    "-map", "0:v", "-map", "[a]"]
        else:
            if cfg.music:
                log(f"[music] file not found: {cfg.music} (continuing without music)")
            cmd += ["-map", "0:v", "-map", "1:a"]
        cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output)]

        errlog = work / "ffmpeg_error.log"
        log(f"[render] {nframes} frames @ {cfg.width}x{cfg.height} {cfg.fps}fps -> {output.name}")
        report("Rendering video: 0%")
        with open(errlog, "wb") as ef:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=ef)
            t_r = time.time()
            try:
                for n in range(nframes):
                    proc.stdin.write(renderer.frame_at(n / cfg.fps).tobytes())
                    if n % 15 == 0 or n == nframes - 1:
                        el = time.time() - t_r
                        eta = el / (n + 1) * (nframes - n - 1)
                        print(f"\r        frame {n + 1}/{nframes}  ({(n + 1) / max(el, 1e-6):.1f} fps, ETA {eta:.0f}s)   ",
                              end="", file=sys.stderr, flush=True)
                        report(f"Rendering video: {int((n + 1) * 100 / nframes)}%")
                        if n == nframes - 1:
                            print(file=sys.stderr)
                proc.stdin.close()
            except BrokenPipeError:
                pass
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError("ffmpeg encoding failed:\n" + errlog.read_text(errors="ignore"))

        # ---- thumbnail ----
        report("Creating thumbnail and subtitles...")
        thumb = output.with_suffix(".png")
        renderer.frame_at(min(1.6, total * 0.3)).save(thumb)
        log(f"[done] {output}  ({output.stat().st_size / 1e6:.1f} MB, {time.time() - t_start:.0f}s)")
        log(f"       subtitles: {srt_path.name}   thumbnail: {thumb.name}")
        report("Video ready.")
        return output
    finally:
        for sc in script.scenes:
            if sc.clip is not None:
                sc.clip.close()
        if not cfg.keep_temp and not cfg.workdir:
            shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Self-test (fully offline)
# --------------------------------------------------------------------------------------
def selftest() -> int:
    log("== SELFTEST: offline end-to-end run (synthetic voice, procedural visuals) ==")
    tmp = Path(tempfile.mkdtemp(prefix="aivideo_selftest_"))
    cfg = Config(width=480, height=270, fps=12, tts="tone", llm="template", images="procedural",
                 scenes=3, preset="ultrafast", crf=28, min_scene=2.0)
    script = template_script("Selftest topic", 3)
    out = generate_video(cfg, script, tmp / "selftest.mp4")
    info = probe_info(out)
    ok = ("Video: h264" in info) and ("Audio: aac" in info) and "480x270" in info
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0
    ok = ok and dur > 5 and out.with_suffix(".srt").exists() and out.with_suffix(".png").exists()
    log(f"   duration={dur:.1f}s  h264+aac={'yes' if ok else 'NO'}")

    log("== SELFTEST 2: real-footage pipeline (local clips -> director -> edit -> render) ==")
    media = tmp / "media"
    media.mkdir()
    for name, src in (("street_walk", "testsrc2"), ("night_study", "smptebars")):
        run_ffmpeg(["-f", "lavfi", "-i", f"{src}=size=640x360:rate=24", "-t", "3", "-pix_fmt", "yuv420p",
                    str(media / f"{name}.mp4")])
    cfg2 = Config(width=480, height=270, fps=12, tts="tone", llm="template", scenes=3, preset="ultrafast",
                  crf=28, min_scene=2.0, workdir=str(tmp / "work2"),
                  clips=real_video.ClipSettings(provider="local", media_dir=str(media), shot_seconds=2.0))
    out2 = generate_video(cfg2, template_script("Selftest footage", 3), tmp / "footage.mp4")
    ok2 = out2.exists() and (tmp / "footage.shots.json").exists() and "Video: h264" in probe_info(out2)
    log(f"   real-footage render={'yes' if ok2 else 'NO'}")
    ok = ok and ok2
    shutil.rmtree(tmp, ignore_errors=True)
    log("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate a narrated video from a topic, a text, or a JSON script.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("topic", nargs="?", help="Video topic (used by the LLM / template)")
    p.add_argument("-o", "--output", default="output.mp4")
    src = p.add_argument_group("script source")
    src.add_argument("--script", help="Load a script JSON (skips the LLM)")
    src.add_argument("--text", help="Text file with your own narration; it is split into scenes")
    src.add_argument("--save-script", help="Save the generated script JSON here (edit it, then use --script)")
    src.add_argument("--scenes", type=int, default=6)
    src.add_argument("--duration", type=int, default=60, help="Target seconds (hint for the LLM)")
    src.add_argument("--lang", default="en", help="Narration language code (en, es, fr, de, ar, am ...)")
    src.add_argument("--tone", default="friendly and informative")
    src.add_argument("--llm", default="auto", choices=["auto", "anthropic", "openai", "ollama", "template"])
    src.add_argument("--llm-model", default="")
    v = p.add_argument_group("voice")
    v.add_argument("--tts", default="auto", choices=["auto", "edge", "gtts", "pyttsx3", "espeak", "say", "tone", "none"])
    v.add_argument("--voice", default="")
    v.add_argument("--voice-pitch", default="+0Hz",
                   help="Edge TTS pitch adjustment, e.g. +8Hz or -5Hz (used with --tts edge)")
    v.add_argument("--laugh-dir", help="Folder with real father.wav, mother.wav and helen.wav laugh recordings")
    v.add_argument("--rate", type=float, default=1.0, help="Speech speed multiplier")
    vis = p.add_argument_group("look")
    vis.add_argument("--aspect", default="16:9", choices=list(ASPECTS))
    vis.add_argument("--resolution", help="Override, e.g. 1920x1080")
    vis.add_argument("--fps", type=int, default=30)
    vis.add_argument("--theme", default="ocean", choices=list(THEMES))
    vis.add_argument("--images", default="auto", choices=["auto", "procedural", "local", "pexels", "pollinations"])
    vis.add_argument("--media-dir", help="Folder with your own images (use with --images local)")
    vis.add_argument("--font", help="Path to a .ttf/.otf font (needed for Amharic, Arabic, CJK ...)")
    vis.add_argument("--no-captions", action="store_true")
    vis.add_argument("--no-progress", action="store_true")
    clip = p.add_argument_group("real footage (instead of drawn illustrations)")
    clip.add_argument("--clips", default="none", choices=list(real_video.PROVIDERS),
                      help="Video source: local-ai (open model, generated on this computer), pexels, fal, "
                           "replicate, local files, or none (animated illustrations)")
    clip.add_argument("--clip-mode", default="t2v", choices=["t2v", "i2v"],
                      help="Video mode: local-ai supports t2v; fal supports t2v and i2v")
    clip.add_argument("--clip-model", default="", help="Model id/path (local-ai defaults to Wan2.1 T2V 1.3B)")
    clip.add_argument("--clip-image-model", default="", help="fal i2v: override the still-image model id")
    clip.add_argument("--clip-params", default="", help="Extra JSON merged into the model request")
    clip.add_argument("--clip-style", default=real_video.DEFAULT_STYLE, help="Style text added to every prompt")
    clip.add_argument("--shot-seconds", type=float, default=0.0,
                      help="Average shot length (0 = provider default: stock 6s, AI 5s)")
    clip.add_argument("--max-clips", type=int, default=120, help="Safety cap on clips per video")
    clip.add_argument("--clip-workers", type=int, default=3, help="Parallel downloads / generations")
    clip.add_argument("--shots", help="Use an edited shot plan (the <output>.shots.json from a previous run)")
    clip.add_argument("--dry-run", action="store_true", help="Plan shots and write <output>.shots.json, spend nothing")
    p.add_argument("--music", help="Background music file (mp3/wav); auto-ducked under the voice")
    p.add_argument("--music-volume", type=float, default=0.14)
    p.add_argument("--preview", action="store_true", help="Fast low-res draft (640x360 @ 15fps)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--keep-temp", action="store_true")
    p.add_argument("--selftest", action="store_true", help="Run an offline end-to-end test and exit")
    p.add_argument("--version", action="version", version=__version__)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if not (args.topic or args.script or args.text):
        build_parser().error("give a topic, or --script FILE, or --text FILE (or run --selftest)")

    w, h = ASPECTS[args.aspect]
    if args.resolution:
        m = re.fullmatch(r"(\d+)x(\d+)", args.resolution.lower())
        if not m:
            build_parser().error("--resolution must look like 1920x1080")
        w, h = int(m.group(1)), int(m.group(2))
    fps, preset = args.fps, "medium"
    if args.preview:
        scale = 640 / max(w, h) if w >= h else 640 / max(w, h)
        w, h, fps, preset = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2, 15, "ultrafast"
    w, h = w // 2 * 2, h // 2 * 2

    cfg = Config(width=w, height=h, fps=fps, theme=args.theme, lang=args.lang, tone=args.tone,
                 scenes=args.scenes, duration=args.duration, llm=args.llm, llm_model=args.llm_model,
                 tts=args.tts, voice=args.voice, voice_pitch=args.voice_pitch,
                 speech_rate=args.rate, laugh_dir=args.laugh_dir, images=args.images,
                 media_dir=args.media_dir, music=args.music, music_volume=args.music_volume,
                 font=args.font, captions=not args.no_captions, progress_bar=not args.no_progress,
                 preset=preset, seed=args.seed, keep_temp=args.keep_temp)
    try:
        clip_params = json.loads(args.clip_params) if args.clip_params else {}
        if not isinstance(clip_params, dict):
            raise ValueError
    except ValueError:
        build_parser().error("--clip-params must be a JSON object, e.g. '{\"duration\": \"5\"}'")
    cfg.clips = real_video.ClipSettings(
        provider=args.clips, mode=args.clip_mode, model=args.clip_model, image_model=args.clip_image_model,
        params=clip_params, style=args.clip_style, shot_seconds=args.shot_seconds, max_clips=args.max_clips,
        workers=args.clip_workers, media_dir=args.media_dir, plan_file=args.shots, dry_run=args.dry_run,
        seed=args.seed)

    if args.script:
        script = Script.from_json(json.loads(Path(args.script).read_text(encoding="utf-8")))
    elif args.text:
        script = script_from_text(Path(args.text).read_text(encoding="utf-8"), args.scenes,
                                  title=args.topic or "")
    else:
        script = generate_script(args.topic, cfg)

    if args.save_script:
        Path(args.save_script).write_text(json.dumps(script.to_json(), indent=2, ensure_ascii=False),
                                          encoding="utf-8")
        log(f"[script] saved to {args.save_script}")

    log(f'[script] "{script.title}" - {len(script.scenes)} scenes')
    out = generate_video(cfg, script, Path(args.output))
    if args.dry_run and args.clips != "none":
        log(f"[dry-run] review {out.with_suffix('.shots.json').name}, then run again without --dry-run "
            f"(add --shots {out.with_suffix('.shots.json').name} to use your edits).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
