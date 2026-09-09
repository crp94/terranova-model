"""Upload the export directory + model card to the Hugging Face repo. Needs a write token: HF_TOKEN in the environment or a prior `hf auth login`.

Usage: HF_TOKEN=... .venv/bin/python tools/upload_hub.py --export /path/to/terranova-release-weights
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo, get_token

FILES = ("model.safetensors", "config.json", "tasks.json", "countries.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", required=True, help="directory written by tools/export_weights.py")
    ap.add_argument("--repo", default="crp94/terranova")
    ap.add_argument("--message", default="TerraNova v0.1.0 weights")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN") or get_token()   # env var, else the token saved by `hf auth login`
    if not token:
        raise SystemExit("set HF_TOKEN to a Hugging Face write token, or run `hf auth login` first")
    export = Path(a.export)
    missing = [f for f in FILES if not (export / f).exists()]
    if missing:
        raise SystemExit(f"export directory is missing {missing}")
    create_repo(a.repo, token=token, exist_ok=True, repo_type="model")
    with tempfile.TemporaryDirectory() as tmp:
        for f in FILES:
            shutil.copy(export / f, tmp)
        shutil.copy(Path(__file__).with_name("model_card.md"), Path(tmp) / "README.md")
        HfApi().upload_folder(folder_path=tmp, repo_id=a.repo, token=token, commit_message=a.message)
    print("uploaded to https://huggingface.co/" + a.repo)


if __name__ == "__main__":
    main()
