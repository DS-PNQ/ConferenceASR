import os

import uvicorn
import yaml

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # config.yaml + app/ are relative
# public models only: an expired stored `hf auth login` token made every hub call 401 and MT fell
# to MockMT (2026-12-05). Gated models still get `hf_token` / HF_TOKEN passed explicitly.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=cfg.get("host", "127.0.0.1"),
                port=int(cfg.get("port", 8000)), reload=False)
