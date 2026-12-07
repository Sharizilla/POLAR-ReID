"""Dataset Verification, Compliant Setup Guide & Checkpoint Pre-Downloader for POLAR-ReID.

Usage:
    # 1. Edit USER_CONFIG below and run `python scripts/prepare_datasets.py`, OR pass CLI flags:
    python scripts/prepare_datasets.py --data_root ./data --verify
    python scripts/prepare_datasets.py --ckpt_dir ./checkpoints --download_ckpts all
    python scripts/prepare_datasets.py --data_root ./data --guide

Ethical Compliance:
    DukeMTMC-reID is strictly excluded. MSMT17 requires signing the official Peking University
    academic license agreement (EULA) and therefore is NOT redistributed via unauthorized links.
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.datasets import load_reid_dataset
from core.hub import DEFAULT_HF_REPO, PRESET_WEIGHTS

# =============================================================================
# USER CONFIG — Edit here to run directly from an IDE (`python scripts/prepare_datasets.py`)
# =============================================================================
USER_CONFIG = {
    "data_root": os.environ.get("REID_DATA_ROOT", "./data"),
    "ckpt_dir": os.environ.get("REID_CKPT_DIR", "./checkpoints"),
    "verify": True,
    "guide": False,
    "download_ckpts": "none",  # "none" | "all" | "clip" | "cnn"
    "extract_zip": "",         # Optional local archive path to auto-extract into data_root
}

DATASET_SPECS: List[Dict[str, str]] = [
    {
        "key": "market1501",
        "name": "Market-1501",
        "folder": "Market-1501-v15.09.15/",
        "expected": "12,936 train | 3,368 query | 19,732 gallery (6 cams)",
        "official_url": "https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html",
        "note": "Public academic benchmark (Zheng et al., ICCV 2015). Also mirrored on HuggingFace / Kaggle.",
    },
    {
        "key": "msmt17",
        "name": "MSMT17 (V1)",
        "folder": "MSMT17_V1/",
        "expected": "30,248 train | 11,659 query | 82,161 gallery (15 cams)",
        "official_url": "https://www.pkuvmc.com/dataset.html",
        "note": "Official EULA required (Wei et al., CVPR 2018). Extract so list_{train,query,gallery}.txt sit in MSMT17_V1/.",
    },
    {
        "key": "cuhk03_detected",
        "name": "CUHK03-NP (Detected)",
        "folder": "cuhk03-np/detected/",
        "expected": "7,365 train | 1,400 query | 5,332 gallery (2 cams)",
        "official_url": "https://github.com/zhunzhong07/person-re-ranking/tree/master/CUHK03-NP",
        "note": "New Protocol split (Zhong et al., CVPR 2017).",
    },
    {
        "key": "cuhk03_labeled",
        "name": "CUHK03-NP (Labeled)",
        "folder": "cuhk03-np/labeled/",
        "expected": "7,368 train | 1,400 query | 5,328 gallery (2 cams)",
        "official_url": "https://github.com/zhunzhong07/person-re-ranking/tree/master/CUHK03-NP",
        "note": "New Protocol split (Zhong et al., CVPR 2017).",
    },
    {
        "key": "personx",
        "name": "PersonX (SpCL 6-Cam)",
        "folder": "personx/",
        "expected": "9,840 train | 5,136 query | 30,816 gallery (6 cams)",
        "official_url": "https://github.com/yxgeee/SpCL",
        "note": "Standard SpCL 6-camera synthetic split (Sun & Zheng, CVPR 2019).",
    },
]


def print_setup_guide(data_root: str) -> None:
    print("\n================ POLAR-ReID COMPLIANT DATASET SETUP GUIDE ================")
    print(f"Expected root directory (`--data_root` or `REID_DATA_ROOT`): {os.path.abspath(data_root)}")
    print("Ethical Notice: DukeMTMC-reID is strictly excluded.\n")
    print(f"{data_root}/")
    print("├── Market-1501-v15.09.15/   # bounding_box_train/, query/, bounding_box_test/")
    print("├── MSMT17_V1/               # train/, test/, list_train.txt, list_query.txt, list_gallery.txt")
    print("├── cuhk03-np/               # detected/ & labeled/")
    print("└── personx/                 # bounding_box_train/, query/, bounding_box_test/\n")
    for sp in DATASET_SPECS:
        print(f"- {sp['name']} ({sp['folder']})")
        print(f"    Official Source : {sp['official_url']}")
        print(f"    Expected Counts : {sp['expected']}")
        print(f"    Notes           : {sp['note']}")
    print("==========================================================================\n")


def verify_datasets(data_root: str) -> bool:
    print(f"\n=== Verifying ReID Datasets under: {os.path.abspath(data_root)} ===")
    if not os.path.isdir(data_root):
        print(f"[MISSING] data_root does not exist: {data_root}")
        print_setup_guide(data_root)
        return False

    print(f"{'Dataset':24s} | {'Status':8s} | {'Train':7s} | {'Query':7s} | {'Gallery':8s} | {'Cams':4s} | Path")
    print("-" * 104)
    all_ok = True
    missing_keys: List[str] = []
    for sp in DATASET_SPECS:
        key = sp["key"]
        try:
            ds = load_reid_dataset(key, data_root)
            cams = len({s.camid for s in ds.gallery})
            ok = len(ds.query) > 0 and len(ds.gallery) > 0
            status = "OK" if ok else "EMPTY"
            if not ok:
                all_ok = False
                missing_keys.append(key)
            print(
                f"{sp['name']:24s} | {status:8s} | {len(ds.train):7d} | {len(ds.query):7d} | "
                f"{len(ds.gallery):8d} | {cams:4d} | {ds.root}"
            )
        except Exception as exc:
            all_ok = False
            missing_keys.append(key)
            print(f"{sp['name']:24s} | {'MISSING':8s} | {'-':>7s} | {'-':>7s} | {'-':>8s} | {'-':>4s} | {exc}")

    if all_ok:
        print("\n[PASS] All 5 compliant ReID benchmark splits verified and ready.")
    else:
        print(f"\n[INCOMPLETE] Missing splits: {missing_keys}. Run with `--guide` for official download links.")
    return all_ok


def download_checkpoints(mode: str, ckpt_dir: str, hf_repo: str = DEFAULT_HF_REPO) -> None:
    from huggingface_hub import hf_hub_download

    os.makedirs(ckpt_dir, exist_ok=True)
    if mode == "all":
        keys = list(PRESET_WEIGHTS.keys())
    elif mode == "clip":
        keys = [k for k in PRESET_WEIGHTS if "clipreid" in k]
    elif mode == "cnn":
        keys = [k for k in PRESET_WEIGHTS if "resnet50" in k]
    else:
        return

    print(f"\n=== Pre-downloading {len(keys)} Checkpoints from HF Hub ({hf_repo}) -> {os.path.abspath(ckpt_dir)} ===")
    for k in keys:
        fname = PRESET_WEIGHTS[k]
        target = os.path.join(ckpt_dir, fname)
        if os.path.isfile(target):
            mb = os.path.getsize(target) / (1024 ** 2)
            print(f"  [EXISTS] {fname:36s} ({mb:6.1f} MB)")
            continue
        print(f"  [FETCH ] {fname} ...", flush=True)
        path = hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=ckpt_dir)
        mb = os.path.getsize(path) / (1024 ** 2)
        print(f"  [DONE  ] {fname:36s} ({mb:6.1f} MB) -> {path}", flush=True)


def extract_local_archive(zip_path: str, data_root: str) -> None:
    if not zip_path:
        return
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    os.makedirs(data_root, exist_ok=True)
    print(f"[EXTRACT] {zip_path} -> {data_root} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)
    print("[EXTRACT] Done.")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="POLAR-ReID Dataset Verifier & Checkpoint Pre-Downloader")
    parser.add_argument("--data_root", type=str, default=USER_CONFIG["data_root"])
    parser.add_argument("--ckpt_dir", type=str, default=USER_CONFIG["ckpt_dir"])
    parser.add_argument("--verify", action="store_true", default=False, help="Verify all 5 compliant dataset splits")
    parser.add_argument("--guide", action="store_true", default=False, help="Print official dataset setup guide")
    parser.add_argument("--download_ckpts", type=str, default=USER_CONFIG["download_ckpts"], choices=["none", "all", "clip", "cnn"])
    parser.add_argument("--extract_zip", type=str, default=USER_CONFIG["extract_zip"], help="Optional local .zip to extract into data_root")
    parser.add_argument("--hf_repo", type=str, default=DEFAULT_HF_REPO)
    args = parser.parse_args(argv)

    # Default to verify if no explicit action flag was supplied
    do_verify = args.verify or (not args.guide and args.download_ckpts == "none" and not args.extract_zip and USER_CONFIG["verify"])

    if args.extract_zip:
        extract_local_archive(args.extract_zip, args.data_root)
    if args.guide:
        print_setup_guide(args.data_root)
    if args.download_ckpts != "none":
        download_checkpoints(args.download_ckpts, args.ckpt_dir, hf_repo=args.hf_repo)
    if do_verify:
        ok = verify_datasets(args.data_root)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
