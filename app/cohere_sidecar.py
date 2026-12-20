"""Cohere Transcribe 2.0 (cohere_asr_v2) worker: one-shot transcription of a buffer.

The backend pins transformers 4.57 for Hy-MT; this model needs transformers >= 5.27.
So cohere_engine.py runs this script with `asr_cohere_python` (a venv that has it).
Stand-alone on purpose: imports nothing from `app`.

argv: model_dir dtype mode     e.g. ".../cohere-transcribe-2.0-nano-cs" bfloat16 verbatim
Fully offline: model_dir must hold config.json, processor_config.json, tokenizer + model.safetensors.

Protocol (binary). In: uint32 n + uint8 language-length + language (ascii, empty = detect)
  + n float32 samples @16 kHz. Out: b"READY <json>\\n" once loaded (or b"ERROR <msg>\\n" and exit),
  then one JSON line {"text": ..., "ms": ...} per request.
"""
import json
import struct
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def read_exact(f, n):
    b = b""
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            raise EOFError
        b += c
    return b


def main():
    model_id, dtype_name, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    try:
        import numpy as np
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, dtype_name) if dev == "cuda" else torch.float32
        proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, local_files_only=True).to(dev).eval()
        torch.set_num_threads(2)  # GPU does the work; leave cores for the rest
    except Exception as e:  # noqa: BLE001 — parent reports ASR unavailable
        out.write(b"ERROR " + str(e).replace("\n", " ").encode() + b"\n")
        out.flush()
        return
    out.write(b"READY " + json.dumps({"device": dev, "dtype": str(dtype).replace("torch.", "")}).encode() + b"\n")
    out.flush()

    while True:
        try:
            n, ln = struct.unpack("<IB", read_exact(inp, 5))
            lang = read_exact(inp, ln).decode() or None
            x = np.frombuffer(read_exact(inp, 4 * n), dtype=np.float32)
        except EOFError:
            return
        t0 = time.perf_counter()
        text = ""
        try:
            if x.size >= 1600:  # < 0.1 s: nothing to say
                with torch.inference_mode():
                    r = proc.apply_transcription_request([x], language=[lang], transcript_mode=mode)
                    r = r.to(dev, dtype=model.dtype)
                    # bound the decode: a loop on noise stops at ~8 tokens/s of audio
                    ids = model.generate(**r, max_new_tokens=int(16 + 8 * x.size / 16000))
                    text = proc.decode(ids, skip_special_tokens=True, audio_chunk_index=r["audio_chunk_index"])[0].strip()
        except Exception as e:  # noqa: BLE001 — one bad buffer must not kill the stream
            text = ""
            print(f"cohere decode failed: {e}", file=sys.stderr)
        out.write(json.dumps({"text": text, "ms": int((time.perf_counter() - t0) * 1000)}).encode() + b"\n")
        out.flush()


if __name__ == "__main__":
    main()
