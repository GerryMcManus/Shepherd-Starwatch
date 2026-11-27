"""Display an explicitly selected PNG image/mask pair before building a dataset."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/.matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/data-inspection.png"))
    args = parser.parse_args()
    with Image.open(args.image) as opened:
        image = np.asarray(opened.convert("L"))
    with Image.open(args.mask) as opened:
        mask = np.asarray(opened.convert("L"))
    if image.shape != mask.shape:
        parser.error(f"Image {image.shape} and mask {mask.shape} have different shapes.")
    print(f"Image shape: {image.shape}; mask values: {np.unique(mask)[:20]}")
    print("Verify the label convention; this preview assumes nonzero pixels mean trail.")
    # Subsample only for display; do not overwrite originals or change coordinates.
    stride = max(1, int(np.ceil(max(image.shape) / 1400)))
    image, mask = image[::stride, ::stride], mask[::stride, ::stride]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image, cmap="gray")
    axes[1].imshow(mask, cmap="gray")
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.6)
    for ax, title in zip(axes, ["Image", "Provided mask", "Check alignment"]):
        ax.set_title(title)
        ax.axis("off")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
