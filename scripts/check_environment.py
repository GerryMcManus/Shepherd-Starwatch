"""Report installed versions and available PyTorch devices."""
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

print(f"Python: {sys.version.split()[0]}; machine: {platform.machine()}")
for name in ["torch", "numpy", "Pillow", "matplotlib", "astropy"]:
    try:
        print(f"{name}: {version(name)}")
    except PackageNotFoundError:
        print(f"{name}: not installed; run python -m pip install -e '.[dev]'")
try:
    import torch
    print(f"CUDA: {torch.cuda.is_available()}")
    print(f"Apple MPS: {torch.backends.mps.is_available()}")
    print("CPU: available")
except ImportError:
    pass
