"""Offline text-to-speech for the speaker buttons: sherpa-onnx Piper VITS, CPU, no VRAM.

Same voices and front-end as the OnSpeak47 phone app (D:/onspeak47-motion, pipeline/tts/PiperBackend.java),
from its `piper_tts_rev6.zip` pack (scripts/get_tts.py):
  tts_dir/piper/espeak-ng-data   shared by vi + en
  tts_dir/piper_vi  NGHI-TTS duyoryx3175, synthesized at VI_SPEED then pitched up VI_PITCH (+1 semitone, same length)
  tts_dir/piper_en  en_US-libritts_r-medium, speaker 0
  tts_dir/piper_zh  zh_CN-chaowen-medium, lexicon.txt + rule FSTs
vi/zh digits are spelled out first (espeak reads them in English). A voice loads on its first
request and every voice is dropped after tts_idle_unload seconds without a request.
"""
from __future__ import annotations

import io
import logging
import re
import threading
from fractions import Fraction
from pathlib import Path

log = logging.getLogger("conf.tts")

VI_SPEED = 0.832           # Piper speed that makes vi audio 2^(1/12) longer (OnSpeak47 ear test ab18)
VI_PITCH = 2 ** (1 / 12)   # then resampled this much faster: +1 semitone, duration back to normal


# ---- number front-ends (ports of OnSpeak47 ViTextEncoder.spellNumbers / ZhTextNormalizer) --------------

_VI_DIGIT = "không một hai ba bốn năm sáu bảy tám chín".split()
_VI_NUM = re.compile(r"[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?|[0-9]+(?:,[0-9]+)?|[0-9]+(?:\.[0-9]+)?")


def _vi_triple(n: int, full: bool) -> str:
    h, t, u = n // 100, n // 10 % 10, n % 10
    w = [_VI_DIGIT[h], "trăm"] if h or full else []
    if t == 0:
        if u:
            w += (["lẻ"] if w else []) + [_VI_DIGIT[u]]
    else:
        w += ["mười"] if t == 1 else [_VI_DIGIT[t], "mươi"]
        if u == 1 and t > 1:
            w.append("mốt")
        elif u == 5:
            w.append("lăm")
        elif u:
            w.append(_VI_DIGIT[u])
    return " ".join(w)


def vi_int(digits: str) -> str:
    d = digits.lstrip("0") or "0"
    if len(d) > 12:
        return " ".join(_VI_DIGIT[int(c)] for c in digits)
    v = int(d)
    if v == 0:
        return _VI_DIGIT[0]
    g = [v // 1000 ** i % 1000 for i in range(4)]
    top = max(i for i in range(4) if g[i])
    out = [_vi_triple(g[i], i != top) + (" " + ("", "nghìn", "triệu", "tỷ")[i] if i else "")
           for i in range(top, -1, -1) if g[i]]
    return " ".join(out)


def vi_spell_numbers(text: str) -> str:
    """'32%' -> 'ba mươi hai phần trăm'; 1.500 = 1500, 3,5 = ba phẩy năm."""
    def one(m):
        n, frac = m.group(), None
        if "," in n:
            n, frac = n.split(",", 1)
        elif not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", n) and "." in n:
            n, frac = n.split(".", 1)
        w = vi_int(n.replace(".", ""))
        if frac:
            w += " phẩy " + " ".join(_VI_DIGIT[int(c)] for c in frac)
        return f" {w} "
    return _VI_NUM.sub(one, text).replace("%", " phần trăm ")


_ZH_DIGIT = "零一二三四五六七八九"


def _zh_section(n: int, first: bool, has_unit: bool) -> str:
    if first and has_unit and n == 2:
        return "两"
    d, unit = (n // 1000, n // 100 % 10, n // 10 % 10, n % 10), "千百十"
    out, started, zero = "", False, False
    for i in range(4):
        if d[i] == 0:
            zero = zero or started
            continue
        if zero:
            out, zero = out + "零", False
        if not started and first and i == 2 and d[i] == 1:
            out += "十"
        elif not started and first and i == 0 and d[i] == 2:
            out += "两千"
        else:
            out += _ZH_DIGIT[d[i]] + (unit[i] if i < 3 else "")
        started = True
    return out


def zh_int(digits: str) -> str:
    s = digits.lstrip("0") or "0"
    if len(s) > 10:
        return "".join(_ZH_DIGIT[int(c)] for c in digits)
    v = int(s)
    if v == 0:
        return "零"
    sec = [v // 10000 ** i % 10000 for i in range(3)]
    top = max(i for i in range(3) if sec[i])
    out, gap = "", False
    for i in range(top, -1, -1):
        if sec[i] == 0:
            gap = True
            continue
        if out and (gap or sec[i] < 1000):
            out += "零"
        gap = False
        out += _zh_section(sec[i], i == top, i > 0) + ("", "万", "亿")[i]
    return out


def zh_normalize(text: str) -> str:
    """'32%' -> '百分之三十二', '15' -> '十五', '2026年' -> '二零二六年'."""
    text = re.sub(r"([0-9]{4})(?=\s*年)", lambda m: "".join(_ZH_DIGIT[int(c)] for c in m.group(1)), text)

    def one(m):
        w = zh_int(m.group(1).replace(",", ""))
        if m.group(2):
            w += "点" + "".join(_ZH_DIGIT[int(c)] for c in m.group(2))
        return "百分之" + w if m.group(3) else w
    return re.sub(r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]+))?(\s*[%％])?", one, text)


# ---- engine ---------------------------------------------------------------------------------------------

class PiperTTS:
    def __init__(self, cfg: dict):
        self.dir = Path(cfg.get("tts_dir") or "models/tts")
        self.threads = int(cfg.get("tts_threads", 2))
        self.idle = float(cfg.get("tts_idle_unload", 120))
        self._voices: dict = {}
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def langs(self) -> list[str]:
        if not self.dir.is_dir():
            return []
        return sorted(d.name[6:] for d in self.dir.glob("piper_*") if d.is_dir() and any(d.glob("*.onnx")))

    def _voice(self, lang: str):
        v = self._voices.get(lang)
        if v is not None:
            return v
        d = self.dir / f"piper_{lang}"
        onnx = min(d.glob("*.onnx"), default=None) if d.is_dir() else None
        if onnx is None:
            raise LookupError(f"no TTS voice for '{lang}' (run scripts/get_tts.py)")
        import sherpa_onnx

        lex = lang == "zh"  # zh: lexicon + rule FSTs; vi/en: espeak phonemes from the shared piper/ dir
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx), tokens=str(d / "tokens.txt"), lexicon=str(d / "lexicon.txt") if lex else "",
            data_dir="" if lex else str(self.dir / "piper" / "espeak-ng-data"))
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=self.threads, provider="cpu"),
            rule_fsts=",".join(str(p) for p in sorted(d.glob("*.fst"))) if lex else "")
        v = self._voices[lang] = sherpa_onnx.OfflineTts(cfg)
        log.info("TTS voice loaded: %s (%s)", lang, onnx.name)
        return v

    def synth(self, text: str, lang: str) -> bytes:
        """-> 16-bit mono WAV bytes. LookupError when the language has no voice."""
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        if text.isupper():
            text = text.lower()  # same-language copies are raw UPPERCASE ASR; espeak would spell them
        text = vi_spell_numbers(text) if lang == "vi" else zh_normalize(text) if lang == "zh" else text
        with self._lock:
            audio = self._voice(lang).generate(text, sid=0, speed=VI_SPEED if lang == "vi" else 1.0)
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self.idle, self.unload)
            self._timer.daemon = True
            self._timer.start()
        y = np.asarray(audio.samples, dtype=np.float32)
        if lang == "vi" and y.size:  # PitchShift.up: resample p/q faster at the same rate = higher pitch
            r = Fraction(VI_PITCH).limit_denominator(200)
            y = np.clip(resample_poly(y, r.denominator, r.numerator), -1, 1).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, y, audio.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def unload(self) -> dict:
        with self._lock:
            was = sorted(self._voices)
            self._voices.clear()
        if was:
            log.info("TTS voices unloaded: %s", ", ".join(was))
        return {"unloaded": was}

    def status(self) -> dict:
        return {"backend": "sherpa-onnx piper", "device": "cpu", "langs": self.langs(),
                "loaded": sorted(self._voices)}


if __name__ == "__main__":  # python -m app.tts_engine  (needs scripts/get_tts.py voices)
    assert vi_spell_numbers("32%").split() == "ba mươi hai phần trăm".split()
    assert vi_int("1500") == "một nghìn năm trăm" and vi_int("105") == "một trăm lẻ năm"
    assert vi_int("21") == "hai mươi mốt" and vi_int("15") == "mười lăm" and vi_int("2005") == "hai nghìn không trăm lẻ năm"
    assert vi_spell_numbers("3,5").split() == "ba phẩy năm".split()
    assert zh_normalize("32%") == "百分之三十二" and zh_normalize("15") == "十五" and zh_normalize("2026年") == "二零二六年"
    assert zh_int("20000") == "两万" and zh_int("1005") == "一千零五" and zh_normalize("3.14") == "三点一四"
    print("number front-ends ok")
    t = PiperTTS({"tts_idle_unload": 5})
    for lang, s in (("en", "Good morning."), ("vi", "Xin chào, 25 người."), ("zh", "大家好，15个人。")):
        if lang in t.langs():
            wav = t.synth(s, lang)
            assert wav[:4] == b"RIFF" and len(wav) > 8000, lang
            print(lang, len(wav), "bytes ok")
    try:
        t.synth("Bonjour", "fr")
        raise AssertionError("fr should have no voice")
    except LookupError:
        print("missing voice -> LookupError ok")
