"""Listen-button voices: the OnSpeak47 Piper pack (rev6), same files the phone app downloads.

  python scripts/get_tts.py [piper_tts_rev6.zip]   # -> models/tts/{piper,piper_vi,piper_en,piper_zh}

vi NGHI-TTS duyoryx3175, en libritts_r-medium, zh chaowen-medium (fp32, sherpa-onnx VITS) + the shared
espeak-ng-data. 199 MB, SHA-256 checked. A local copy of the zip skips the download.
Licences: the vi/en voices are fine-tuned lineages; check them before any commercial use.
"""
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DST = ROOT / "models" / "tts"
URL = "https://github.com/DS-PNQ/OnSpeak47-npu-models/releases/download/tts-piper-rev6/piper_tts_rev6.zip"
SHA = "41b6015923527930714a433e1cb60b15926da1066c17d39b55472731042f3371"

if all(any((DST / f"piper_{l}").glob("*.onnx")) for l in ("vi", "en", "zh")):
    sys.exit(print(f"already installed ({DST})"))
with tempfile.TemporaryDirectory() as tmp:
    zp = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp) / "piper_tts_rev6.zip"
    if not zp.is_file():
        print("downloading", URL, "(199 MB) ...")
        urllib.request.urlretrieve(URL, zp)
    h = hashlib.sha256()
    with open(zp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != SHA:
        sys.exit(f"SHA-256 mismatch for {zp}")
    with zipfile.ZipFile(zp) as z:
        if any(n.startswith(("/", "\\")) or ".." in Path(n).parts for n in z.namelist()):
            sys.exit("unsafe path in zip")
        z.extractall(DST)
print(f"ready: {DST} ({sum(f.stat().st_size for f in DST.rglob('piper*/**/*') if f.is_file()) / 1e6:.0f} MB)")
