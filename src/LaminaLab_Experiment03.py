"""Train a U-Net for binary basal-lamina segmentation on TIFF patches.

Set DATA_ROOT to a directory containing Train/Images, Train/Masks,
Validation/Images, and Validation/Masks. Run with:
    python laminalab_training_improved.py
"""
from pathlib import Path
import csv
import random

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from scipy.ndimage import distance_transform_edt


# --------------------------- Configuration ---------------------------
SEED = 42
BATCH_SIZE = 4
EPOCHS = 200
LEARNING_RATE = 1e-4
THRESHOLD = 0.5
# Scan validation predictions at these thresholds. The best validation Dice
# threshold is saved with the best checkpoint and used for final TIFF output.
THRESHOLDS = tuple(round(float(x), 2) for x in np.arange(0.10, 0.91, 0.05))
# Save a diagnostic set of validation predictions after every N epochs.
PREVIEW_EVERY = 5
NUM_PREVIEW_IMAGES = 4
# Loss weights: increase DICE_WEIGHT if the structure is very sparse; increase
# CONTINUITY_WEIGHT cautiously if predictions are fragmented.
# Explicitly penalize missed foreground pixels. Start moderately; tune using
# validation precision/recall rather than increasing this blindly.
POSITIVE_PIXEL_WEIGHT = 8.0
FOREGROUND_PATCH_BOOST = 2.0
BCE_WEIGHT = 0.40
DICE_WEIGHT = 0.55
CONTINUITY_WEIGHT = 0.05
BOUNDARY_WEIGHT = 2.0
BOUNDARY_RADIUS = 3
# DATA_ROOT = Path(r"/content/LaminaLab_Neustart_20261217/Originaldaten/Patches")
DATA_ROOT = Path(r"../images/patches")
# Keep this experiment separate from the existing 150-epoch run/checkpoints.
OUTPUT_DIR = Path(r"../output")
MODEL_DIR = OUTPUT_DIR / "../model"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
RESUME_CHECKPOINT = Path(r"../model/last_training_checkpoint.pth")
BEST_CHECKPOINT = Path(r"../model/best_unet.pth")
INITIAL_WEIGHTS = Path(r"../model/Experiment02_best_epoch28.pth")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale or RGB image to normalized float32 grayscale."""
    if image.ndim == 3:
        if image.shape[-1] not in (3, 4):
            raise ValueError(f"Unsupported image shape: {image.shape}")
        image = image[..., :3].astype(np.float32)
        image = (0.299 * image[..., 0] + 0.587 * image[..., 1]
                 + 0.114 * image[..., 2])
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got {image.shape}")
    image = image.astype(np.float32, copy=False)
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - low) / (high - low), 0, 1).astype(np.float32)


class LaminaDataset(Dataset):
    def __init__(self, image_dir: Path, mask_dir: Path, augment=False):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.augment = augment
        self.image_files = sorted(self.image_dir.glob("*.tif"))
        # Also accept .tiff files.
        self.image_files += sorted(self.image_dir.glob("*.tiff"))
        self.mask_files = sorted(self.mask_dir.glob("*.tif"))
        self.mask_files += sorted(self.mask_dir.glob("*.tiff"))
        images = {p.name: p for p in self.image_files}
        masks = {p.name: p for p in self.mask_files}
        if not images:
            raise ValueError(f"No TIFF images found in {self.image_dir}")
        if images.keys() != masks.keys():
            missing_masks = sorted(images.keys() - masks.keys())
            missing_images = sorted(masks.keys() - images.keys())
            raise ValueError(
                f"Image/mask filenames do not match. Missing masks: {missing_masks}; "
                f"missing images: {missing_images}"
            )
        # Ensure deterministic matching by filename.
        self.image_files = [images[name] for name in sorted(images)]
        self.mask_files = [masks[name] for name in sorted(images)]
        # Cache which patches contain any labeled foreground. This supports
        # sampling foreground patches more often without loading them at every
        # training step.
        self.has_foreground = []
        foreground_pixels = 0
        total_pixels = 0
        for mask_path in self.mask_files:
            mask = np.asarray(tifffile.imread(mask_path))
            foreground = mask > 0
            self.has_foreground.append(bool(np.any(foreground)))
            foreground_pixels += int(foreground.sum())
            total_pixels += int(foreground.size)
        self.foreground_pixel_fraction = foreground_pixels / max(total_pixels, 1)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image = normalize_image(tifffile.imread(self.image_files[index]))
        mask = np.asarray(tifffile.imread(self.mask_files[index]))
        if mask.ndim == 3:
            # Color masks are accepted only when all channels encode the same mask.
            mask = mask[..., 0]
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2D mask, got {mask.shape}")
        if image.shape != mask.shape:
            raise ValueError(f"Image/mask size mismatch for {self.image_files[index].name}: "
                             f"{image.shape} vs {mask.shape}")
        # Masks are expected to contain 0 for background and positive values
        # for foreground. This handles both 0/1 and 0/255 masks.
        mask = (mask > 0).astype(np.float32)
        if self.augment:
            # Flips preserve the thin structure and are valid for orientation-
            # independent TEM patches. Rotations are used for square patches.
            if random.random() < 0.5:
                image, mask = np.flip(image, axis=1), np.flip(mask, axis=1)
            if random.random() < 0.5:
                image, mask = np.flip(image, axis=0), np.flip(mask, axis=0)
            if image.shape[0] == image.shape[1] and random.random() < 0.5:
                k = random.randrange(1, 4)
                image, mask = np.rot90(image, k), np.rot90(mask, k)
        # Give pixels near the annotated thin structure more influence. This
        # avoids a large background area dominating the pixel-wise BCE loss.
        if mask.any() and BOUNDARY_RADIUS > 0:
            # from scipy.ndimage import distance_transform_edt
            distance = distance_transform_edt(1.0 - mask)
            boundary_weights = 1.0 + (BOUNDARY_WEIGHT - 1.0) * np.exp(
                -distance / float(BOUNDARY_RADIUS)
            )
        else:
            boundary_weights = np.ones_like(mask, dtype=np.float32)
        image_tensor = torch.from_numpy(image.copy()).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0)
        weight_tensor = torch.from_numpy(boundary_weights.astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor, weight_tensor, self.image_files[index].name


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)
        self.bottleneck = DoubleConv(256, 512)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat((self.up4(b), e4), dim=1))
        d3 = self.dec3(torch.cat((self.up3(d4), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.out(d1)


def dice_loss(logits, targets, smooth=1.0):
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    dice = (2 * intersection + smooth) / (probs.sum(dim=1) + targets.sum(dim=1) + smooth)
    return 1 - dice.mean()


def continuity_loss(logits, targets):
    """Penalize breaks between adjacent labeled foreground pixels.

    Applied only where adjacent target pixels are both foreground, so it
    encourages local continuity without asking the model to invent bridges.
    """
    probs = torch.sigmoid(logits)
    terms = []
    for dim in (-1, -2):
        left = probs.narrow(dim, 0, probs.size(dim) - 1)
        right = probs.narrow(dim, 1, probs.size(dim) - 1)
        target_left = targets.narrow(dim, 0, targets.size(dim) - 1)
        target_right = targets.narrow(dim, 1, targets.size(dim) - 1)
        pair_mask = target_left * target_right
        if pair_mask.sum() > 0:
            pair_probability = left * right
            terms.append(((1.0 - pair_probability) * pair_mask).sum() / pair_mask.sum())
    if not terms:
        return logits.new_zeros(())
    return torch.stack(terms).mean()


def combined_loss(logits, targets, pixel_weights):
    pixel_bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets,
        pos_weight=logits.new_tensor(POSITIVE_PIXEL_WEIGHT),
        reduction="none",
    )
    weighted_bce = (pixel_bce * pixel_weights).sum() / pixel_weights.sum().clamp_min(1.0)
    return (BCE_WEIGHT * weighted_bce
            + DICE_WEIGHT * dice_loss(logits, targets)
            + CONTINUITY_WEIGHT * continuity_loss(logits, targets))


def update_counts(logits, targets, counts, threshold):
    pred = torch.sigmoid(logits) >= threshold
    truth = targets >= 0.5
    counts[0] += (pred & truth).sum().item()  # TP
    counts[1] += (pred & ~truth).sum().item()  # FP
    counts[2] += (~pred & truth).sum().item()  # FN


def scores(counts):
    tp, fp, fn = counts
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return dice, iou


def save_validation_previews(model, dataset, epoch, threshold=THRESHOLD):
    """Save image, target, probability map, and thresholded prediction per patch.

    Uses the first validation patches in the deterministic dataset order so
    previews can be compared consistently between epochs.
    """
    preview_dir = OUTPUT_DIR / "Training_Previews" / f"epoch_{epoch:03d}"
    preview_dir.mkdir(parents=True, exist_ok=True)
    n = min(NUM_PREVIEW_IMAGES, len(dataset))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n), squeeze=False)
    model.eval()

    with torch.inference_mode():
        for i in range(n):
            image, target, _, filename = dataset[i]
            logits = model(image.unsqueeze(0).to(DEVICE))
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
            target_np = target[0].numpy()
            pred_np = (probability >= threshold).astype(np.uint8)

            stem = Path(filename).stem
            # Save arrays with their native numeric meaning for later analysis.
            tifffile.imwrite(preview_dir / f"{stem}_target.tif", target_np.astype(np.uint8) * 255)
            tifffile.imwrite(preview_dir / f"{stem}_probability.tif", probability.astype(np.float32))
            tifffile.imwrite(preview_dir / f"{stem}_prediction_thr_{threshold:.2f}.tif", pred_np * 255)

            axes[i, 0].imshow(image[0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[i, 0].set_title(f"Input: {filename}")
            axes[i, 1].imshow(target_np, cmap="gray", vmin=0, vmax=1)
            axes[i, 1].set_title("Target mask")
            axes[i, 2].imshow(probability, cmap="magma", vmin=0, vmax=1)
            axes[i, 2].set_title("Predicted probability")
            axes[i, 3].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
            axes[i, 3].set_title(f"Prediction (threshold {threshold:.2f})")
            for ax in axes[i]:
                ax.axis("off")

    fig.tight_layout()
    fig.savefig(preview_dir / "validation_contact_sheet.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return preview_dir


def best_threshold_metrics(threshold_counts):
    """Return best Dice threshold and its corresponding global Dice/IoU."""
    results = {threshold: scores(counts) for threshold, counts in threshold_counts.items()}
    best_dice = max(value[0] for value in results.values())
    tied_thresholds = [threshold for threshold, value in results.items()
                       if value[0] == best_dice]
    best_threshold = min(tied_thresholds, key=lambda threshold: abs(threshold - THRESHOLD))
    return best_threshold, results[best_threshold][0], results[best_threshold][1], results


def save_checkpoint(path, model, optimizer, epoch, best_val_dice, history, threshold):
    """Write a complete resumable training checkpoint atomically."""
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_dice": best_val_dice,
        "history": history,
        "threshold": threshold,
        "seed": SEED,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = LaminaDataset(DATA_ROOT / "train" / "images", DATA_ROOT / "train" / "masks", augment=True)
    val_ds = LaminaDataset(DATA_ROOT / "validation" / "images", DATA_ROOT / "validation" / "masks")
    sample_weights = [FOREGROUND_PATCH_BOOST if has_fg else 1.0
                      for has_fg in train_ds.has_foreground]
    foreground_patch_fraction = sum(train_ds.has_foreground) / len(train_ds)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=DEVICE.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=DEVICE.type == "cuda")

    model = UNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_model_path = BEST_CHECKPOINT
    history = []
    best_val_dice = -1.0
    start_epoch = 1
    if RESUME_CHECKPOINT.is_file():
        checkpoint = torch.load(RESUME_CHECKPOINT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_dice = float(checkpoint.get("best_val_dice", -1.0))
        history = checkpoint.get("history", [])
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if DEVICE.type == "cuda" and checkpoint.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        print(f"Resuming from epoch {start_epoch} using {RESUME_CHECKPOINT}")
        if start_epoch > EPOCHS:
            print(f"Checkpoint already reached configured EPOCHS={EPOCHS}; nothing to train.")
            return
    elif INITIAL_WEIGHTS.is_file():
        # Warm-start weights only. Optimizer state is intentionally fresh
        # because the loss and sampling strategy changed for this experiment.
        initial = torch.load(INITIAL_WEIGHTS, map_location=DEVICE, weights_only=True)
        state = initial.get("model_state_dict", initial)
        model.load_state_dict(state)
        print(f"Initialized model weights from {INITIAL_WEIGHTS}; starting a fresh optimizer.")
    print(f"Device: {DEVICE}; train patches: {len(train_ds)}; validation patches: {len(val_ds)}")
    print(f"Training patches containing foreground: {foreground_patch_fraction:.1%}; "
          f"foreground patch boost: {FOREGROUND_PATCH_BOOST:g}x; "
          f"foreground pixel fraction: {train_ds.foreground_pixel_fraction:.4%}; "
          f"positive-pixel weight: {POSITIVE_PIXEL_WEIGHT:g}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        for images, masks, pixel_weights, _ in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            pixel_weights = pixel_weights.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = combined_loss(logits, masks, pixel_weights)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)
        train_loss = train_loss_sum / len(train_ds)

        model.eval()
        val_loss_sum = 0.0
        threshold_counts = {threshold: [0, 0, 0] for threshold in THRESHOLDS}
        with torch.no_grad():
            for images, masks, pixel_weights, _ in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                pixel_weights = pixel_weights.to(DEVICE)
                logits = model(images)
                loss = combined_loss(logits, masks, pixel_weights)
                val_loss_sum += loss.item() * images.size(0)
                for threshold, counts in threshold_counts.items():
                    update_counts(logits, masks, counts, threshold)
        val_loss = val_loss_sum / len(val_ds)
        best_threshold, val_dice, val_iou, threshold_results = best_threshold_metrics(threshold_counts)
        fixed_dice, fixed_iou = threshold_results[THRESHOLD]
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_dice": val_dice, "val_iou": val_iou,
                        "best_threshold": best_threshold, "dice_at_0.50": fixed_dice,
                        "iou_at_0.50": fixed_iou})

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "val_dice": val_dice, "threshold": best_threshold}, best_model_path)
        # Save current weights and optimizer after each completed epoch so an
        # interruption can resume at the next epoch without losing progress.
        save_checkpoint(RESUME_CHECKPOINT, model, optimizer, epoch, best_val_dice,
                        history, best_threshold)
        print(f"Epoch [{epoch:02d}/{EPOCHS}] Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f} | "
              f"best threshold: {best_threshold:.2f} | Dice@0.50: {fixed_dice:.4f}")

        if PREVIEW_EVERY > 0 and epoch % PREVIEW_EVERY == 0:
            preview_dir = save_validation_previews(model, val_ds, epoch, best_threshold)
            print(f"  Validation previews saved to: {preview_dir}")

    # Save training history and curves.
    history_path = OUTPUT_DIR / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot([h["train_loss"] for h in history], label="Train")
    axes[0].plot([h["val_loss"] for h in history], label="Validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot([h["val_dice"] for h in history], label="Dice")
    axes[1].plot([h["val_iou"] for h in history], label="IoU")
    axes[1].set_title("Validation metrics"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # Run inference with the best checkpoint and save binary 8-bit TIFF masks.
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_threshold = float(checkpoint.get("threshold", THRESHOLD))
    model.eval()
    with torch.no_grad():
        for images, _, _, names in val_loader:
            logits = model(images.to(DEVICE))
            probabilities = torch.sigmoid(logits).cpu().numpy()
            predicted = (probabilities >= final_threshold).astype(np.uint8)
            for name, mask, probability in zip(names, predicted[:, 0], probabilities[:, 0]):
                tifffile.imwrite(PREDICTION_DIR / name, mask * 255)
                probability_path = PREDICTION_DIR / f"{Path(name).stem}_probability.tif"
                tifffile.imwrite(probability_path, probability.astype(np.float32))

    print(f"Best checkpoint: {best_model_path.resolve()}")
    print(f"Threshold from best validation Dice: {final_threshold:.2f}")
    print(f"Latest resumable checkpoint: {RESUME_CHECKPOINT.resolve()}")
    print(f"Training history: {history_path.resolve()}")
    print(f"Training plot: { (OUTPUT_DIR / 'training_curves.png').resolve()}")
    print(f"Validation predictions: {PREDICTION_DIR.resolve()}")


if __name__ == "__main__":
    main()
