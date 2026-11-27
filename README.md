# Satellite Trail ID

Learn to train a PyTorch model that detects satellite trails, then connect those detections to orbital predictions to identify likely individual satellites.

**Status: a working learning starter, not a completed satellite identifier.** It includes a small U-Net, a synthetic overfitting exercise, a PNG image/mask inspector, and an ASTA dataset downloader. Real-data training, evaluation, orbital matching, and the app interface are upcoming milestones. No real-image accuracy or satellite-identification results are claimed.

## What to download

| Item | Needed now? | How |
| --- | --- | --- |
| Python 3.11 or newer | Yes | Already available on the Mac where this repo was created. Else use [python.org](https://www.python.org/downloads/). Python 3.11 or 3.12 is a conservative starting choice. |
| Git | Yes | Already available on that Mac. |
| Python libraries | Yes | Install this project in its own virtual environment using the commands below. |
| ASTA application catalog | Optional first look | `python scripts/download_data.py --catalog` (about 1 MB). This is a published results table, not image/mask training data or independent ground truth. |
| ASTA image archive | When starting real data | `python scripts/download_data.py --images` (about 18 GB compressed, plus extraction space). |
| JupyterLab | Optional | `python -m pip install -e '.[notebooks]'` |
| Pretrained model weights | No | The first exercise trains the included small network from scratch. |
| Orbital records | Later | Retrieve appropriate predictions when implementing matching. No full satellite catalog download is needed to begin. |

Do not install CUDA on a Mac. The exercise defaults to CPU and can use Apple MPS if your installed environment supports it. See [official PyTorch installation guidance](https://pytorch.org/get-started/locally/) for other platforms, especially NVIDIA GPU systems.

## Start here

**Using PyCharm:** follow the [PyCharm setup and first-exercise walkthrough](docs/PYCHARM_GUIDE.md). Open the `satellite-trail-id` repository folder and select its `.venv/bin/python`. Create the environment and install dependencies first if this is a fresh checkout. The guide includes Run/Debug configurations, code explanations, and debugger exercises.

The terminal commands below also work in PyCharm's integrated terminal. They are useful if you set up a fresh checkout on another machine.

Open a terminal in this repository. If the local `.venv` already exists, skip its creation.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/check_environment.py
```

The installation downloads PyTorch, NumPy, Pillow, Matplotlib, Astropy, pytest, and their dependencies. It does not download the astronomy dataset. Allow several hundred MB or more for libraries and the environment; package sizes vary.

### First exercise: learn the training loop

```sh
trail-exercise --steps 120
```

Open `runs/first-exercise/predictions.png` and `loss.png`. The command also saves `model.pt` and `exercise.json`, and verifies that reloading the checkpoint reproduces the predictions.

This intentionally trains and displays the same tiny synthetic dataset. It tests that learning and checkpointing work; it does **not** measure generalization. Start by reading [the learning guide](docs/LEARNING.md) alongside `src/trail_id/exercise.py`.

Optional Apple GPU experiment:

```sh
trail-exercise --steps 120 --device mps --output runs/mps-exercise
```

For a tiny exercise the CPU may be faster. An unavailable GPU produces an explicit error rather than silently changing devices.

### Get real training data

```sh
python scripts/download_data.py --catalog
python scripts/download_data.py --images
```

The image download supports resuming when the server supports byte ranges and verifies the archive's published MD5. Do not interrupt the checksum stage unnecessarily. No automatic archive extraction occurs. Open `data/raw/asta/Processed.zip` with your archive application after download. Keep extracted data under `data/`, which Git ignores.

If Zenodo rate-limits a request, retry later or download directly from the [official ASTA record](https://zenodo.org/records/11642424). Inspect the archive layout before choosing pairs; the starter deliberately does not guess filenames or label conventions.

Preview a specific PNG pair (replace these example filenames with real extracted paths):

```sh
trail-inspect data/raw/asta/example-image.png data/raw/asta/example-mask.png
```

Check the printed mask values and the overlay. This inspection command assumes nonzero mask pixels mark trails; confirm that against the actual dataset before training. It displays an overview without changing original files.

## Development checks

```sh
python -m pytest -q
```

Tests cover segmentation output shape and gradient flow, repeatable synthetic data, and safe download restart behavior when a server ignores the resume request. `requirements-tested.txt`, if present, records one tested environment; it is not a cross-platform dependency lock.

## Project milestones

1. **Learn the loop:** run the synthetic exercise and explain every training step.
2. **Inspect real data:** understand image/mask pairs, source provenance, and preprocessing.
3. **Train on real patches:** split by original exposure before cropping; keep test data untouched. Implement this pipeline next.
4. **Evaluate:** compare to a classical line detector, report false alarms and missed trails, and inspect errors.
5. **Prove one identity:** use a manually marked trail in a telescope image with timestamp, exposure length, observing site, and reliable pixel-to-sky mapping.
6. **Connect and present:** fit segments to predicted masks, preserve patch coordinates, rank orbital matches, and build the review interface.

Training PNGs may lack the metadata required for orbital identification. These can initially be separate datasets. A learned mask identifies likely trail pixels, not the satellite's identity. Orbital matching should return ambiguity or no reliable match when appropriate.

## Repository map

```text
src/trail_id/model.py          Small U-Net and segmentation loss
src/trail_id/synthetic.py      Artificial image/mask learning data
src/trail_id/exercise.py       Readable training and checkpoint exercise
src/trail_id/inspect_data.py   Inspect real PNG image/mask pairs
scripts/download_data.py      Explicit small/large dataset downloads
scripts/check_environment.py  Package versions and device availability
docs/LEARNING.md               Your first sessions and PyTorch concepts
docs/PYCHARM_GUIDE.md          PyCharm setup, running, and debugger walkthrough
tests/                        Starter verification
data/                         Ignored downloaded/extracted files
runs/                         Ignored figures, logs, and weights
```

## Git and sharing

The project is backed up to a private GitHub repository through the `origin` remote. Keep data, checkpoints, credentials, local IDE settings, and the virtual environment out of Git. Check the README and repository contents before changing visibility. No public license for the original code has been selected yet.

## Sources and attribution

- [ASTA dataset, Stoppa (2024)](https://zenodo.org/records/11642424), DOI 10.5281/zenodo.11642424.
- [ASTA paper](https://arxiv.org/abs/2407.19461) and [authors' implementation](https://github.com/FiorenSt/ASTA). The authors' released model uses TensorFlow/Keras. This starter contains an independently written small PyTorch U-Net, not a conversion of their model or a reproduction of their results.
- [PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html).
- [SatChecker field-of-view predictions](https://satchecker.readthedocs.io/en/develop/fov.html), for the later matching stage.

Check dataset usage terms and cite the dataset and paper in any results you publish. Do not redistribute the archive as part of this repository.
