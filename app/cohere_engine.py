"""Cohere Transcribe 2.0 ASR (cohere_asr_v2, offline encoder-decoder) behind the
sherpa-onnx streaming calls StreamingSession makes.

The model runs in app/cohere_sidecar.py under `asr_cohere_python` (transformers >= 5.27;
the backend pins 4.57 for Hy-MT). Streaming is re-decode: a stream buffers audio, a
partial re-transcribes the whole buffer at most every `asr_cohere_partial_s`, and the
final (input_finished) transcribes it once more in full. Idle audio is never decoded:
partials only run when the session asks for a result (an open segment).

Same interface as ZipformerEngine: ensure_loaded / transcribe_array / transcribe_file /
new_stream / correct / status. Glossary terms only drive correct() (no hotword biasing).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.zipformer_engine import ZipformerEngine

log = logging.getLogger("conf.asr")

ROOT = Path(__file__).resolve().parent.parent
MAX_SECONDS = 30.0  # the processor chunks past 35 s; a live segment is cut at max_segment (20 s)
LANGS = {"vietnamese": "vi", "english": "en", "chinese": "zh", "korean": "ko", "japanese": "ja",
         **{c: c for c in ("vi", "en", "zh", "ko", "ja")}}


class CohereStream:
    """Audio buffer + the text of its last decode."""

    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.n = 0          # samples buffered
        self.done_n = -1    # samples covered by `text`
        self.text = ""
        self.finished = False
        self.cost = 0.0     # seconds the last decode took
        self.language = None  # Settings › Spoken language; None = Cohere detects it

    def accept_waveform(self, sr: int, x):
        x = np.asarray(x, dtype=np.float32).ravel()
        if x.size:
            self.parts.append(x)
            self.n += x.size

    def input_finished(self):
        self.finished = True

    def audio(self) -> np.ndarray:
        x = np.concatenate(self.parts) if self.parts else np.zeros(0, np.float32)
        self.parts = [x[-int(16000 * MAX_SECONDS):]]  # bounded, whatever the session does
        # trailing zero padding (finalize pads for Zipformer's look-ahead) is not speech
        return np.trim_zeros(x, "b")[-int(16000 * MAX_SECONDS):]


class CohereRecognizer:
    """The sherpa-onnx OnlineRecognizer calls StreamingSession uses."""

    def __init__(self, eng: "CohereEngine"):
        self.eng = eng

    def create_stream(self, hotwords: str | None = None) -> CohereStream:
        return CohereStream()

    def is_ready(self, s: CohereStream) -> bool:
        return s.finished and s.done_n != s.n

    def decode_stream(self, s: CohereStream):
        n, t0 = s.n, time.perf_counter()
        s.text = self.eng.decode(s.audio(), s.language)
        s.done_n, s.cost = n, time.perf_counter() - t0

    def get_result(self, s: CohereStream) -> str:
        if (not s.finished and s.n >= self.eng.first_partial_samples
                and s.n - s.done_n >= max(self.eng.partial_samples, int(16000 * 2 * s.cost))):
            # at least twice the last decode's time between partials: when the GPU is shared
            # with Hy-MT a 20 s re-decode takes ~2-4 s, and partials must leave room for MT
            self.decode_stream(s)
        return s.text

    def get_result_all(self, s: CohereStream):
        # ponytail: no token times, so a speaker change relabels the row instead of splitting
        # it (StreamingSession._split needs them); the v2 alignment head could supply them
        return SimpleNamespace(text=self.get_result(s), tokens=[], timestamps=[])


class CohereEngine(ZipformerEngine):
    backend = "cohere-transformers"

    def __init__(self, cfg: dict):  # noqa: super().__init__ would look for Zipformer files
        self.cfg = cfg
        d = Path(os.getenv("ASR_MODEL", cfg.get("asr_cohere_model", "")))
        if not (d / "config.json").is_file():  # other machines: models/cohere-transcribe-2.0-nano-cs
            d = ROOT / "models" / "cohere-transcribe-2.0-nano-cs"
        self.model_dir = d
        self.python = str(cfg.get("asr_cohere_python") or sys.executable)
        self.dtype = str(cfg.get("asr_cohere_dtype", "bfloat16"))
        self.mode = str(cfg.get("asr_cohere_mode", "verbatim"))
        self.partial_samples = int(16000 * float(cfg.get("asr_cohere_partial_s", 0.8)))
        # language ID on < ~1.5 s guesses (MEASURED: Vietnamese at 0.8 s came out as Chinese)
        self.first_partial_samples = int(16000 * float(cfg.get("asr_cohere_first_partial_s", 1.5)))
        self.hotwords_score = 0.0
        self.lex_cutoff = float(cfg.get("asr_lexicon_cutoff", 0.85))
        self.gloss_cutoff = float(cfg.get("asr_glossary_cutoff", 0.75))
        self.provider = "cuda"
        self._lock = threading.Lock()  # load
        self._io = threading.Lock()    # one request at a time on the sidecar pipe
        self._rec = None
        self._proc = None
        self.model_id = f"{self.model_dir.name} (cohere, local)"
        atexit.register(self.close)

    def new_stream(self, terms: dict | None = None, language: str | None = None):
        s = self._rec.create_stream()
        s.language = language
        return s

    def ensure_loaded(self, demo_ok: bool = True):
        if self._rec is not None:
            return
        with self._lock:
            if self._rec is not None:
                return
            try:
                if not (self.model_dir / "model.safetensors").is_file():
                    raise FileNotFoundError(f"no Cohere model in {self.model_dir}")
                log.info("Loading Cohere ASR %s (%s) with %s", self.model_dir.name, self.dtype, self.python)
                env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
                env.pop("PYTHONPATH", None)  # the sidecar venv brings its own transformers
                self._proc = subprocess.Popen(
                    [self.python, str(ROOT / "app" / "cohere_sidecar.py"), str(self.model_dir), self.dtype, self.mode],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                line = self._proc.stdout.readline().decode(errors="replace").strip()
                if not line.startswith("READY"):
                    self.close()
                    raise RuntimeError(line or "Cohere sidecar exited")
                self.provider = json.loads(line[5:] or "{}").get("device", "cuda")
                self._rec = CohereRecognizer(self)
                self.decode(np.zeros(16000, np.float32))  # CUDA warm-up: the first decode costs ~0.8 s
                log.info("ASR ready: %s on %s", self.model_id, self.provider)
            except Exception as e:
                log.warning("Cohere ASR load failed: %s", e)
                if not demo_ok:
                    raise
                log.warning("ASR unavailable and demo_ok=True — transcriptions will be empty.")
                self._rec = False

    def decode(self, x: np.ndarray, language: str | None = None) -> str:
        """Transcribe mono float32 16 kHz audio on the sidecar."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        lang = LANGS.get(str(language or "").lower(), "").encode()
        with self._io:
            p = self._proc
            if p is None or p.poll() is not None:
                raise RuntimeError("Cohere sidecar is not running")
            p.stdin.write(struct.pack("<IB", x.size, len(lang)) + lang + x.tobytes())
            p.stdin.flush()
            line = p.stdout.readline()
        if not line:
            raise RuntimeError("Cohere sidecar exited")
        return json.loads(line).get("text", "")

    def transcribe_array(self, pcm: np.ndarray, sr: int, language=None, terms=None) -> tuple[str, str]:
        """Transcribe mono float32 audio. Returns ("auto", text): language comes from the text."""
        self.ensure_loaded()
        x = np.asarray(pcm, dtype=np.float32).ravel()
        if x.size == 0 or self._rec is False:
            return "auto", ""
        if int(sr) != 16000:
            ratio = 16000 / float(sr)
            idx = (np.arange(int(len(x) * ratio)) / ratio).astype(int)
            x = x[np.clip(idx, 0, len(x) - 1)]
        # ponytail: one decode per MAX_SECONDS window; words cut at a window edge may split
        step = int(16000 * MAX_SECONDS)
        text = " ".join(t for t in (self.decode(np.clip(x[i:i + step], -1, 1), language)
                                    for i in range(0, x.size, step)) if t)
        return "auto", text

    def transcribe_final(self, pcm: np.ndarray, sr: int = 16000) -> tuple[str, str]:
        return self.transcribe_array(pcm, sr)[1], "cohere"

    def redecode_cuda(self, pcm: np.ndarray, sr: int = 16000):
        """The final is already a full one-shot decode: nothing better to re-run."""
        return None, None

    def close(self):
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass

    def status(self) -> dict:
        return {"model": self.model_id, "backend": self.backend, "device": self.provider,
                "dir": str(self.model_dir), "ready": self.loaded and self._rec is not False}
