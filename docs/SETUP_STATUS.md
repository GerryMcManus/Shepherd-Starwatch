# Setup record

Prepared on November 27, 2026.

- Local Git repository initialized on branch `main`.
- Python 3.11.3 environment created in `.venv`.
- Project dependencies installed successfully; `pip check` found no broken requirements.
- PyTorch 2.15.0 installed. CPU works. Neither CUDA nor Apple MPS was exposed to this session; this is not a complete assessment of the computer's GPU capability.
- All three starter tests passed.
- The 120-step synthetic exercise completed. Training loss decreased from approximately 1.5125 to 0.0739. These are training/debugging values, not real-image accuracy.
- Saved and reloaded model weights reproduced predictions within the exercise's tolerance.
- Figures and checkpoint are in `runs/first-exercise/` and are intentionally ignored by Git.
- Downloaded the approximately 1 MB ASTA application catalog into `data/raw/asta/`.
- The approximately 18 GB image archive has not been downloaded or extracted.
- JupyterLab has not been installed; it is optional.
- After initial setup, a private GitHub repository was created and configured as the `origin` remote.

## Your next session

Open the `satellite-trail-id` repository folder in PyCharm and follow [the PyCharm walkthrough](PYCHARM_GUIDE.md). Select `.venv/bin/python` within the repository. On a fresh checkout, create the environment and install dependencies first using the README instructions.

Alternatively, from PyCharm's terminal in the repository folder:

```sh
source .venv/bin/activate
python scripts/check_environment.py
trail-exercise --steps 120 --output runs/my-first-exercise
```

Read `docs/LEARNING.md`, then open your prediction and loss figures. Try explaining the five training-loop operations before changing the network.

When ready for real images:

```sh
python scripts/download_data.py --images
```

Data and generated files stay out of Git. Real-data training and orbital matching still need to be implemented; this repository is the learning foundation.
