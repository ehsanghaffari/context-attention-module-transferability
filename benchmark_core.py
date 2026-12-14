from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


from context_modules import build_context_module


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: str
    mask: str
    split: str


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_rgb(path: str | Path) -> np.ndarray:
    # Stored raster coordinates are the annotation reference; never auto-rotate JPEGs.
    arr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if arr is None:
        raise RuntimeError(f"Could not read image: {path}")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def read_mask(path: str | Path, encoding: str) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RuntimeError(f"Could not read mask: {path}")
    if arr.ndim == 3:
        if arr.shape[2] not in (3, 4) or not (np.array_equal(arr[:,:,0], arr[:,:,1]) and np.array_equal(arr[:,:,0], arr[:,:,2])):
            raise ValueError(f"Non-grayscale mask: {path}")
        arr = arr[:,:,0]
    if encoding in ("white_binary", "black_binary"):
        vals = np.unique(arr)
        if not (np.isin(vals, [0, 1]).all() or np.isin(vals, [0, 255]).all()):
            raise ValueError(f"Non-binary mask {path}: {vals[:20]}; review encoding in config")
        mask = arr > 0
    elif encoding in ("white_threshold127", "black_threshold127"):
        if arr.dtype != np.uint8:
            raise ValueError(f"Threshold mode requires uint8: {path}")
        mask = arr > 127
    else:
        raise ValueError(f"Unknown mask encoding: {encoding}")
    if encoding.startswith("black"):
        mask = ~mask
    return mask.astype(np.uint8)


def pad_to_minimum(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    bottom = max(0, size - h)
    right = max(0, size - w)
    if bottom or right:
        image = cv2.copyMakeBorder(
            image, 0, bottom, 0, right,
            borderType=cv2.BORDER_REFLECT_101 if h > 1 and w > 1 else cv2.BORDER_REPLICATE,
        )
        mask = cv2.copyMakeBorder(mask, 0, bottom, 0, right, borderType=cv2.BORDER_CONSTANT, value=0)
    return image, mask


def normalize_image(image: np.ndarray) -> torch.Tensor:
    x = image.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()


class TrainPatchDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        mask_encoding: str,
        tile_size: int,
        seed: int,
        crops_per_image: int = 2,
        positive_crop_probability: float = 0.70,
    ):
        self.samples = list(samples)
        self.mask_encoding = mask_encoding
        self.tile_size = tile_size
        self.seed = seed
        self.crops_per_image = crops_per_image
        self.positive_crop_probability = positive_crop_probability
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.samples) * self.crops_per_image

    def _rng(self, idx: int):
        return random.Random(self.seed + self.epoch * 1000003 + idx * 9176)

    def __getitem__(self, idx: int):
        sample = self.samples[idx % len(self.samples)]
        rng = self._rng(idx)
        image = read_rgb(sample.image)
        mask = read_mask(sample.mask, self.mask_encoding)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask shape mismatch: {sample.image}")
        valid = np.ones_like(mask, dtype=np.uint8)
        image, mask = pad_to_minimum(image, mask, self.tile_size)
        valid = np.pad(valid, ((0,mask.shape[0]-valid.shape[0]),(0,mask.shape[1]-valid.shape[1])))

        h, w = mask.shape
        max_y = h - self.tile_size
        max_x = w - self.tile_size

        def random_xy():
            y = rng.randint(0, max_y) if max_y > 0 else 0
            x = rng.randint(0, max_x) if max_x > 0 else 0
            return x, y

        x0, y0 = random_xy()
        if rng.random() < self.positive_crop_probability and mask.any():
            for _ in range(12):
                x_try, y_try = random_xy()
                crop = mask[y_try:y_try + self.tile_size, x_try:x_try + self.tile_size]
                if crop.any():
                    x0, y0 = x_try, y_try
                    break

        image = image[y0:y0 + self.tile_size, x0:x0 + self.tile_size]
        mask = mask[y0:y0 + self.tile_size, x0:x0 + self.tile_size]
        valid = valid[y0:y0 + self.tile_size, x0:x0 + self.tile_size]

        if rng.random() < 0.5:
            image = np.flip(image, axis=1)
            mask = np.flip(mask, axis=1)
            valid = np.flip(valid, axis=1)
        if rng.random() < 0.5:
            image = np.flip(image, axis=0)
            mask = np.flip(mask, axis=0)
            valid = np.flip(valid, axis=0)

        k = rng.randint(0, 3)
        if k:
            image = np.rot90(image, k, axes=(0, 1))
            mask = np.rot90(mask, k, axes=(0, 1))
            valid = np.rot90(valid, k, axes=(0, 1))

        # Mild photometric augmentation, image only.
        image_f = image.astype(np.float32)
        contrast = rng.uniform(0.90, 1.10)
        brightness = rng.uniform(-12.0, 12.0)
        image_f = np.clip(image_f * contrast + brightness, 0, 255).astype(np.uint8)

        x = normalize_image(image_f)
        y = torch.from_numpy(np.ascontiguousarray(mask[None, ...])).float()
        return x, y, torch.from_numpy(np.ascontiguousarray(valid[None])).float()


class ContextSegmentationModel(nn.Module):
    def __init__(self, host: str, module_name: str, pretrained: bool = True):
        super().__init__()
        import segmentation_models_pytorch as smp
        host = host.lower()
        if host == "unet":
            base = smp.Unet(
                encoder_name="resnet34",
                encoder_weights="imagenet" if pretrained else None,
                in_channels=3,
                classes=1,
                activation=None,
            )
        elif host == "segformer_b1":
            base = smp.Segformer(
                encoder_name="mit_b1",
                encoder_weights="imagenet" if pretrained else None,
                in_channels=3,
                classes=1,
                activation=None,
            )
        else:
            raise ValueError(f"Unknown host model: {host}")

        self.host = host
        self.base = base
        channels = int(base.encoder.out_channels[-1])
        self.context = build_context_module(module_name, channels)
        self.module_name = module_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_size = x.shape[-2:]
        features = list(self.base.encoder(x))
        features[-1] = self.context(features[-1])

        # SMP 0.5.x uses decoder(features); older versions may use decoder(*features).
        decoded = self.base.decoder(features)

        logits = self.base.segmentation_head(decoded)
        if logits.shape[-2:] != original_size:
            logits = F.interpolate(logits, size=original_size, mode="bilinear", align_corners=False)
        return logits


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, valid=None) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        if valid is None: valid = torch.ones_like(targets)
        valid = valid.float()
        bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
        probs = torch.sigmoid(logits) * valid
        targets = targets * valid
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets, dims)
        denominator = torch.sum(probs, dims) + torch.sum(targets, dims)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 0.5 * bce + 0.5 * (1.0 - dice.mean())


def _positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


@torch.inference_mode()
def tiled_predict(
    model: nn.Module,
    image: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
    tile_batch_size: int = 8,
    amp: bool = True,
) -> np.ndarray:
    h0, w0 = image.shape[:2]
    pad_b = max(0, tile_size - h0)
    pad_r = max(0, tile_size - w0)
    if pad_b or pad_r:
        image = cv2.copyMakeBorder(
            image, 0, pad_b, 0, pad_r,
            borderType=cv2.BORDER_REFLECT_101 if h0 > 1 and w0 > 1 else cv2.BORDER_REPLICATE,
        )
    h, w = image.shape[:2]
    stride = max(1, tile_size - overlap)
    ys = _positions(h, tile_size, stride)
    xs = _positions(w, tile_size, stride)

    prob_sum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    coords = [(y, x) for y in ys for x in xs]
    for start in range(0, len(coords), tile_batch_size):
        batch_coords = coords[start:start + tile_batch_size]
        tensors = []
        for y, x in batch_coords:
            tile = image[y:y + tile_size, x:x + tile_size]
            tensors.append(normalize_image(tile))
        batch = torch.stack(tensors).to(device, non_blocking=True)

        use_amp = amp and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
            logits = model(batch)
            probs = torch.sigmoid(logits)

        probs = probs[:, 0].float().cpu().numpy()
        if not np.isfinite(probs).all():
            raise FloatingPointError("Non-finite prediction")
        for (y, x), p in zip(batch_coords, probs):
            prob_sum[y:y + tile_size, x:x + tile_size] += p
            count[y:y + tile_size, x:x + tile_size] += 1.0

    out = prob_sum / np.maximum(count, 1e-8)
    return out[:h0, :w0]


def confusion_from_arrays(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int, int]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    return tp, fp, fn, tn


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
    # Empty/empty image contributes perfect agreement; no crack predicted or
    # no reference with a nonempty counterpart contributes zero Dice and IoU.
    union = tp + fp + fn
    return {
        "dice_f1": 2 * tp / (2 * tp + fp + fn) if union else 1.0,
        "iou": tp / union if union else 1.0,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0),
        "recall": tp / (tp + fn) if tp + fn else (1.0 if not fp else 0.0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def cldice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    sk_p = skeletonize(pred)
    sk_g = skeletonize(gt)
    if not sk_p.any() and not sk_g.any():
        return 1.0
    if not sk_p.any() or not sk_g.any():
        return 0.0
    tprec = np.logical_and(sk_p, gt).sum() / max(sk_p.sum(), 1)
    tsens = np.logical_and(sk_g, pred).sum() / max(sk_g.sum(), 1)
    return float(2 * tprec * tsens / max(tprec + tsens, 1e-12))


def boundary_map(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    eroded = ndimage.binary_erosion(m, iterations=1, border_value=0)
    return np.logical_xor(m, eroded)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, radius: int = 2) -> float:
    bp = boundary_map(pred)
    bg = boundary_map(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    dp = ndimage.distance_transform_edt(~bp) <= radius
    dg = ndimage.distance_transform_edt(~bg) <= radius
    precision = np.logical_and(bp, dg).sum() / max(bp.sum(), 1)
    recall = np.logical_and(bg, dp).sum() / max(bg.sum(), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-12))


@torch.inference_mode()
def evaluate_full_images(model, samples, mask_encoding, device, tile_size, overlap,
                         threshold=0.5, tile_batch_size=4, amp=True,
                         advanced=False, desc="eval", rows_path=None, boundary_radius=2):
    model.eval()
    total = np.zeros(4, dtype=np.int64)
    rows = []
    if not samples:
        raise ValueError("Empty evaluation set")
    for sample in tqdm(samples, desc=desc, leave=False):
        image = read_rgb(sample.image)
        gt = read_mask(sample.mask, mask_encoding)
        if image.shape[:2] != gt.shape:
            raise ValueError(f"Shape mismatch: {sample.image}")
        prob = tiled_predict(model, image, device, tile_size, overlap, tile_batch_size, amp)
        pred = prob >= threshold
        counts = confusion_from_arrays(pred, gt)
        total += np.array(counts, dtype=np.int64)
        row = dict(sample_id=sample.sample_id, **metrics_from_counts(*counts))
        row.update(gt_empty=not bool(gt.any()), pred_empty=not bool(pred.any()))
        if advanced:
            row.update(cldice=cldice_score(pred, gt), boundary_f1=boundary_f1(pred, gt, boundary_radius))
        rows.append(row)
    out = metrics_from_counts(*map(int, total))
    out.update(threshold=float(threshold), n_images=len(rows), n_empty_gt=sum(r["gt_empty"] for r in rows),
               mean_image_dice=float(np.mean([r["dice_f1"] for r in rows])))
    if advanced:
        for k in ("cldice", "boundary_f1"):
            out[k] = float(np.mean([r[k] for r in rows]))
            nonempty = [r[k] for r in rows if not r["gt_empty"]]
            out[k+"_nonempty_gt"] = float(np.mean(nonempty)) if nonempty else None
    if rows_path:
        write_rows(rows, rows_path)
    return out


def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


@torch.inference_mode()
def choose_validation_threshold(
    model: nn.Module,
    samples: Sequence[Sample],
    mask_encoding: str,
    device: torch.device,
    tile_size: int,
    overlap: int,
    thresholds: Sequence[float],
    tile_batch_size: int = 8,
    amp: bool = True,
) -> tuple[float, dict]:
    model.eval()
    counts = {float(t): np.zeros(4, dtype=np.int64) for t in thresholds}
    for s in tqdm(samples, desc="threshold scan", leave=False):
        image = read_rgb(s.image)
        gt = read_mask(s.mask, mask_encoding)
        prob = tiled_predict(
            model, image, device, tile_size=tile_size, overlap=overlap,
            tile_batch_size=tile_batch_size, amp=amp,
        )
        for t in thresholds:
            pred = prob >= float(t)
            counts[float(t)] += np.array(confusion_from_arrays(pred, gt), dtype=np.int64)

    rows = {}
    best_t = None
    best_f1 = -1.0
    for t in sorted(thresholds, key=lambda v: (abs(v - 0.5), v)):
        m = metrics_from_counts(*map(int, counts[float(t)]))
        rows[f"{float(t):.2f}"] = m
        if m["dice_f1"] > best_f1 + 1e-12:
            best_f1 = m["dice_f1"]
            best_t = float(t)
    assert best_t is not None
    return best_t, rows


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    amp: bool,
) -> tuple[float, int, int]:
    model.train()
    total_loss = 0.0
    n = 0
    skipped = steps = 0
    for images, masks, valid in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        use_amp = amp and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
            logits = model(images)
            loss = criterion(logits, masks, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < before)
        else:
            loss.backward()
            optimizer.step()
        steps += 1
        bs = images.shape[0]
        total_loss += float(loss.detach().cpu()) * bs
        n += bs
    if not steps or skipped == steps: raise RuntimeError("No successful optimizer updates")
    return total_loss / n, skipped, steps


def save_json(obj: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def profile_model(model: nn.Module, device: torch.device, tile_size: int = 512) -> dict:
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = {"parameters": int(params), "trainable_parameters": int(trainable)}

    dummy = torch.randn(1, 3, tile_size, tile_size, device=device)
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        out["macs_note"] = "THOP hook-based estimate; functional operations including attention matmul may be omitted; not exact total MACs"
        out["macs"] = float(macs)
        out["gmacs"] = float(macs / 1e9)
    except Exception as e:
        out["macs_error"] = repr(e)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(10):
                _ = model(dummy)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            times = []
            for _ in range(30):
                start.record()
                _ = model(dummy)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
        out["latency_ms_mean"] = float(np.mean(times))
        out["latency_ms_sd"] = float(np.std(times, ddof=1))
        out["peak_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    return out


def split_samples(samples: Sequence[Sample]) -> tuple[list[Sample], list[Sample], list[Sample]]:
    train = [x for x in samples if x.split == "train"]
    val = [x for x in samples if x.split == "val"]
    test = [x for x in samples if x.split == "test"]
    return train, val, test


def load_checkpoint_model(
    checkpoint_path: str | Path,
    host: str,
    module_name: str,
    device: torch.device,
) -> nn.Module:
    model = ContextSegmentationModel(host, module_name, pretrained=False).to(device)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
