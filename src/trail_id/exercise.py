"""Deliberately overfit a tiny artificial dataset to learn the training loop."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/.matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .model import TinyUNet, segmentation_loss
from .synthetic import SyntheticTrails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/first-exercise"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available in this Python/PyTorch environment. Use --device cpu.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu.")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    model = TinyUNet().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loader = DataLoader(SyntheticTrails(), batch_size=8, shuffle=False, num_workers=0)
    images, masks = next(iter(loader))
    images, masks = images.to(args.device), masks.to(args.device)
    history = []
    model.train()
    for step in range(args.steps):
        optimizer.zero_grad()
        loss = segmentation_loss(model(images), masks)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if step == 0 or (step + 1) % 20 == 0 or step == args.steps - 1:
            print(f"Step {step+1}/{args.steps}: loss={loss.item():.4f}", flush=True)
    model.eval()
    with torch.inference_mode():
        predictions = model(images).sigmoid().cpu()
    # Portable weights only; never load untrusted checkpoint files.
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    torch.save(state, args.output / "model.pt")
    restored = TinyUNet().eval()
    restored.load_state_dict(torch.load(args.output / "model.pt", weights_only=True))
    with torch.inference_mode():
        reloaded = restored(images.cpu()).sigmoid()
    if not torch.allclose(predictions, reloaded, atol=1e-4, rtol=1e-4):
        raise RuntimeError("Reloaded model predictions differ from the training model.")
    fig, axes = plt.subplots(3, 3, figsize=(9, 8))
    for row in range(3):
        for col, (label, values) in enumerate([
            ("Synthetic image", images.cpu()), ("Correct mask", masks.cpu()),
            ("Predicted score", predictions),
        ]):
            axes[row, col].imshow(values[row, 0], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(label)
            axes[row, col].axis("off")
    fig.suptitle("Training examples only: debugging exercise, not test performance")
    fig.tight_layout()
    fig.savefig(args.output / "predictions.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(history)+1), history)
    ax.set(xlabel="Training step", ylabel="BCE + Dice loss", title="Tiny synthetic training set")
    fig.savefig(args.output / "loss.png", dpi=140)
    plt.close(fig)
    metrics = {"purpose": "synthetic overfitting/debugging only", "seed": 42,
               "steps": args.steps, "device": args.device, "torch_version": torch.__version__,
               "initial_loss": history[0], "final_loss": history[-1], "loss_history": history,
               "checkpoint_reload_verified": True}
    (args.output / "exercise.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved figures, weights, and exercise log to {args.output.resolve()}")
    print("This does not establish performance on real images or identify satellites.")


if __name__ == "__main__":
    main()
