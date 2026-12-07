"""Compliant ReID dataset parsers (Market-1501, MSMT17, CUHK03-NP, PersonX) with fast GPU-friendly loading."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF


@dataclass(frozen=True)
class ReIDSample:
    path: str
    pid: int
    camid: int
    seqid: int = 0
    frame: int = 0
    bbox: int = 0


def _find_subdir(root: str, target_names: List[str]) -> str:
    """Resolve optional nested directory created by unzip."""
    for name in target_names:
        cand = os.path.join(root, name)
        if os.path.isdir(cand):
            return cand
    # Check one level deeper
    for entry in os.listdir(root):
        sub = os.path.join(root, entry)
        if not os.path.isdir(sub):
            continue
        for name in target_names:
            cand = os.path.join(sub, name)
            if os.path.isdir(cand):
                return cand
    raise FileNotFoundError(f"Could not locate any of {target_names} under {root}")


class Market1501Dataset:
    """Standard Market-1501 parser.

    Preserves pid == -1 (junk) and pid == 0 (distractors) in gallery so TTA streams
    remain 100% leak-free; standard ReID evaluation ignores pid == -1 only at metric time.
    """

    def __init__(self, root: str):
        base = _find_subdir(root, ["Market-1501-v15.09.15", "market1501"])
        self.root = base
        self.train = self._parse_dir(os.path.join(base, "bounding_box_train"), filter_junk=True)
        self.query = self._parse_dir(os.path.join(base, "query"), filter_junk=True)
        self.gallery = self._parse_dir(os.path.join(base, "bounding_box_test"), filter_junk=False)

    @staticmethod
    def _parse_dir(dir_path: str, filter_junk: bool) -> List[ReIDSample]:
        pattern = re.compile(r"([-\d]+)_c(\d)s(\d)_(\d+)_(\d+)")
        fallback = re.compile(r"([-\d]+)_c(\d)")
        img_paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")))
        samples: List[ReIDSample] = []
        for p in img_paths:
            bn = os.path.basename(p)
            m = pattern.search(bn)
            if m is not None:
                pid = int(m.group(1))
                camid = int(m.group(2))
                seqid = int(m.group(3))
                frame = int(m.group(4))
                bbox = int(m.group(5))
            else:
                m2 = fallback.search(bn)
                if m2 is None:
                    continue
                pid, camid = int(m2.group(1)), int(m2.group(2))
                seqid, frame, bbox = 0, 0, 0
            if filter_junk and pid == -1:
                continue
            samples.append(ReIDSample(path=p, pid=pid, camid=camid - 1, seqid=seqid, frame=frame, bbox=bbox))
        return samples


class MSMT17Dataset:
    """Standard MSMT17 V1 parser supporting list_*.txt layout."""

    def __init__(self, root: str):
        base = _find_subdir(root, ["MSMT17_V1", "MSMT17", "msmt17"])
        self.root = base
        self.train = self._parse_list(os.path.join(base, "train"), os.path.join(base, "list_train.txt"))
        self.query = self._parse_list(os.path.join(base, "test"), os.path.join(base, "list_query.txt"))
        self.gallery = self._parse_list(os.path.join(base, "test"), os.path.join(base, "list_gallery.txt"))

    @staticmethod
    def _parse_list(img_dir: str, list_path: str) -> List[ReIDSample]:
        tod_map = {"morning": 0, "noon": 1, "afternoon": 2, "evening": 3}
        samples: List[ReIDSample] = []
        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel_path, pid_str = line.split(" ")
                pid = int(pid_str)
                # Filename format: 0000_000_01_0303morning_0015_0.jpg
                parts = os.path.basename(rel_path).split("_")
                camid = int(parts[2]) - 1
                seqid, frame, bbox = 0, 0, 0
                if len(parts) >= 6:
                    sess = parts[3]
                    m_s = re.match(r"(\d+)([a-zA-Z]+)", sess)
                    if m_s is not None:
                        day_num = int(m_s.group(1))
                        tod = tod_map.get(m_s.group(2).lower(), 0)
                        seqid = day_num * 10 + tod
                    try:
                        frame = int(parts[4])
                    except ValueError:
                        frame = 0
                    try:
                        bbox = int(parts[5].split(".")[0])
                    except ValueError:
                        bbox = 0
                samples.append(
                    ReIDSample(
                        path=os.path.join(img_dir, rel_path),
                        pid=pid,
                        camid=camid,
                        seqid=seqid,
                        frame=frame,
                        bbox=bbox,
                    )
                )
        return samples


class CUHK03NPDataset:
    """Standard CUHK03-NP (New Protocol, Zhong et al. CVPR 2017) parser for detected/labeled splits."""

    def __init__(self, root: str, split: str = "detected"):
        assert split in ("detected", "labeled"), f"Unknown CUHK03-NP split: {split}"
        base = _find_subdir(root, ["cuhk03-np", "cuhk03_np", "CUHK03-NP"])
        split_dir = os.path.join(base, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing CUHK03-NP split dir: {split_dir}")
        self.root = split_dir
        self.train = self._parse_dir(os.path.join(split_dir, "bounding_box_train"))
        self.query = self._parse_dir(os.path.join(split_dir, "query"))
        self.gallery = self._parse_dir(os.path.join(split_dir, "bounding_box_test"))

    @staticmethod
    def _parse_dir(dir_path: str) -> List[ReIDSample]:
        pattern = re.compile(r"([-\d]+)_c(\d+)_(\d+)")
        img_paths = sorted(
            glob.glob(os.path.join(dir_path, "*.png")) + glob.glob(os.path.join(dir_path, "*.jpg"))
        )
        samples: List[ReIDSample] = []
        for p in img_paths:
            m = pattern.search(os.path.basename(p))
            if m is None:
                continue
            pid = int(m.group(1))
            camid = int(m.group(2)) - 1
            frame = int(m.group(3))
            samples.append(ReIDSample(path=p, pid=pid, camid=camid, seqid=0, frame=frame, bbox=0))
        return samples


class PersonXDataset:
    """Official SpCL / OpenUnReID PersonX parser (6 street cameras: {3,4,8,10,11,12})."""

    CAM_MAP = {3: 0, 4: 1, 8: 2, 10: 3, 11: 4, 12: 5}

    def __init__(self, root: str):
        base = _find_subdir(root, ["personx", "PersonX", "PersonX_v1", "PersonX_spcl"])
        if os.path.isdir(os.path.join(base, "subset1")):
            base = os.path.join(base, "subset1")
        self.root = base
        self.train = self._parse_dir(os.path.join(base, "bounding_box_train"))
        self.query = self._parse_dir(os.path.join(base, "query"))
        self.gallery = self._parse_dir(os.path.join(base, "bounding_box_test"))

    @classmethod
    def _parse_dir(cls, dir_path: str) -> List[ReIDSample]:
        pattern = re.compile(r"([-\d]+)_c(\d+)s(\d+)_(\d+)")
        fallback = re.compile(r"([-\d]+)_c(\d+)")
        img_paths = sorted(glob.glob(os.path.join(dir_path, "*.jpg")))
        samples: List[ReIDSample] = []
        for p in img_paths:
            bn = os.path.basename(p)
            m = pattern.search(bn)
            if m is not None:
                pid, raw_cam, seqid, frame = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            else:
                m2 = fallback.search(bn)
                if m2 is None:
                    continue
                pid, raw_cam, seqid, frame = int(m2.group(1)), int(m2.group(2)), 0, 0
            if pid == -1:
                continue
            camid = cls.CAM_MAP.get(raw_cam, raw_cam - 1)
            samples.append(ReIDSample(path=p, pid=pid, camid=camid, seqid=seqid, frame=frame, bbox=0))
        return samples


def load_reid_dataset(name: str, root: str):
    key = name.lower().replace("-", "").replace("_", "")
    if key in ("market1501", "market"):
        return Market1501Dataset(root)
    if key in ("msmt17", "msmt17v1", "msmt"):
        return MSMT17Dataset(root)
    if key in ("cuhk03detected", "cuhk03npdetected", "cuhk03det", "cuhk03"):
        return CUHK03NPDataset(root, split="detected")
    if key in ("cuhk03labeled", "cuhk03nplabeled", "cuhk03lab"):
        return CUHK03NPDataset(root, split="labeled")
    if key in ("personx", "personxspcl"):
        return PersonXDataset(root)
    raise ValueError(f"Unsupported dataset: {name}")


def letterbox_pil(img: Image.Image, target_size: Tuple[int, int], fill: Tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    """Resize preserving aspect ratio and pad to target (W, H)."""
    tw, th = target_size
    w, h = img.size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (tw, th), fill)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


class ReIDImageDataset(Dataset):
    """Returns compact uint8 [3, H, W] tensors (4x lower host-to-device bandwidth) or raw PIL images."""

    def __init__(
        self,
        samples: List[ReIDSample],
        mode: str = "resize_256x128",
        return_pil: bool = False,
    ):
        self.samples = samples
        self.mode = mode
        self.return_pil = return_pil

    def __len__(self) -> int:
        return len(self.samples)

    def _preprocess_pil(self, img: Image.Image) -> Image.Image:
        if self.mode == "resize_256x128":
            return img.resize((128, 256), Image.Resampling.BICUBIC)
        if self.mode == "resize_256x256":
            return img.resize((256, 256), Image.Resampling.BICUBIC)
        if self.mode == "letterbox_256":
            return letterbox_pil(img, (256, 256))
        if self.mode == "letterbox_224":
            return letterbox_pil(img, (224, 224))
        if self.mode == "resize_224x224":
            return img.resize((224, 224), Image.Resampling.BICUBIC)
        if self.mode == "native_256x128":
            return img.resize((128, 256), Image.Resampling.BICUBIC)
        if self.mode == "raw":
            return img
        raise ValueError(f"Unknown image mode: {self.mode}")

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        img = self._preprocess_pil(img)
        if self.return_pil:
            return img, s.pid, s.camid, idx
        # PIL -> uint8 tensor [3, H, W]
        arr = TF.pil_to_tensor(img)
        return arr, s.pid, s.camid, idx


def pil_collate_fn(batch):
    imgs, pids, camids, idxs = zip(*batch)
    return list(imgs), torch.tensor(pids, dtype=torch.long), torch.tensor(camids, dtype=torch.long), torch.tensor(idxs, dtype=torch.long)


def build_stream_order(
    samples: List[ReIDSample],
    stream_mode: str = "iid",
    seed: int = 42,
) -> Tuple[List[ReIDSample], List[int]]:
    """Create deterministic causal streaming order preserving ALL samples (including pid == -1 & pid == 0).

    Modes:
    - 'iid': uniform random permutation across all cameras/timestamps
    - 'stride_cam_seq': STRIDE-style single-camera chronological stream (cam 0 -> ... -> cam C-1, sorted by seq/frame/bbox)
    - 'stride_cam_seq_rev': reverse camera order chronological stream
    - 'interleaved_time': global chronological order interleaved across cameras
    """
    n = len(samples)
    if stream_mode == "iid":
        g = torch.Generator()
        g.manual_seed(seed)
        order = torch.randperm(n, generator=g).tolist()
    elif stream_mode == "stride_cam_seq":
        order = sorted(range(n), key=lambda i: (samples[i].camid, samples[i].seqid, samples[i].frame, samples[i].bbox, i))
    elif stream_mode == "stride_cam_seq_rev":
        order = sorted(range(n), key=lambda i: (-samples[i].camid, samples[i].seqid, samples[i].frame, samples[i].bbox, i))
    elif stream_mode == "interleaved_time":
        order = sorted(range(n), key=lambda i: (samples[i].seqid, samples[i].frame, samples[i].camid, samples[i].bbox, i))
    else:
        raise ValueError(f"Unknown stream_mode: {stream_mode}")
    return [samples[i] for i in order], order


def build_eval_loader(
    samples: List[ReIDSample],
    mode: str = "resize_256x128",
    batch_size: int = 128,
    num_workers: int = 6,
    return_pil: bool = False,
) -> DataLoader:
    ds = ReIDImageDataset(samples, mode=mode, return_pil=return_pil)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=not return_pil,
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
        collate_fn=pil_collate_fn if return_pil else None,
    )
