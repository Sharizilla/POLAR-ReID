"""Checkpoint resolver supporting local paths and Hugging Face Hub auto-download.

Supports:
- Local file paths: ./checkpoints/MSMT17_clipreid_ViT-B-16_60.pth
- Hugging Face Hub URIs: hf://Sanicee/<REPO_NAME>/MSMT17_clipreid_ViT-B-16_60.pth
- Default preset aliases: auto:msmt17_clipreid | auto:market1501_clipreid | auto:personx_clipreid
  | auto:msmt17_resnet50_ibn_a | auto:market1501_resnet50_ibn_a | auto:msmt17_resnet50_bot | auto:market1501_resnet50_bot
"""
from __future__ import annotations

import os
from typing import Dict, Optional


DEFAULT_HF_REPO = os.environ.get("REID_HF_REPO", "Sanicee/POLAR-ReID")

PRESET_WEIGHTS: Dict[str, str] = {
    "msmt17_clipreid": "MSMT17_clipreid_ViT-B-16_60.pth",
    "market1501_clipreid": "Market1501_clipreid_ViT-B-16_60.pth",
    "personx_clipreid": "PersonX_clipreid_ViT-B-16_60.pth",
    "msmt17_resnet50_ibn_a": "MSMT17_resnet50_ibn_a_120.pth",
    "market1501_resnet50_ibn_a": "Market1501_resnet50_ibn_a_120.pth",
    "msmt17_resnet50_bot": "MSMT17_resnet50_bot_60.pth",
    "market1501_resnet50_bot": "Market1501_resnet50_bot_60.pth",
}


def resolve_checkpoint(ckpt_spec: str, cache_dir: Optional[str] = None) -> str:
    """Resolve a local path, `auto:<preset>`, or `hf://<repo_id>/<filename>` URI into a local file path."""
    if os.path.isfile(ckpt_spec):
        return os.path.abspath(ckpt_spec)

    if ckpt_spec.startswith("auto:"):
        key = ckpt_spec[len("auto:") :].strip()
        if key not in PRESET_WEIGHTS:
            raise ValueError(f"Unknown checkpoint alias '{key}'. Available: {list(PRESET_WEIGHTS.keys())}")
        fname = PRESET_WEIGHTS[key]
        # Check env var and standard local ./checkpoints before hitting Hugging Face Hub
        for base in [
            os.environ.get("REID_CKPT_DIR", ""),
            "./checkpoints",
        ]:
            if base and os.path.isdir(base):
                cand = os.path.join(base, fname)
                if os.path.isfile(cand):
                    return os.path.abspath(cand)
                # Case-insensitive fallback for user-trained local weights on Linux
                target_low = fname.lower()
                for entry in os.listdir(base):
                    if entry.lower() == target_low and os.path.isfile(os.path.join(base, entry)):
                        return os.path.abspath(os.path.join(base, entry))
        ckpt_spec = f"hf://{DEFAULT_HF_REPO}/{fname}"

    if ckpt_spec.startswith("hf://"):
        body = ckpt_spec[len("hf://") :]
        parts = body.split("/")
        if len(parts) < 3:
            raise ValueError(f"Invalid HF URI '{ckpt_spec}'. Expected hf://<owner>/<repo>/<path/to/file.pth>")
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        from huggingface_hub import hf_hub_download

        print(f"[HF Hub] Downloading {repo_id}/{filename} ...", flush=True)
        return hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)

    raise FileNotFoundError(
        f"Checkpoint not found: '{ckpt_spec}'. Pass a local .pth path, 'auto:msmt17_clipreid', "
        f"or 'hf://<owner>/<repo>/<filename>.pth'."
    )
