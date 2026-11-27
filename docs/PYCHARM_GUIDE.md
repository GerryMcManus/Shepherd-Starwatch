# PyCharm setup and your first training exercise

All commands and file paths in this guide are relative to the `satellite-trail-id` repository root. Install Python 3.11 or newer, Git, and PyCharm if needed. The large astronomy dataset is not needed for this exercise.

## 1. Open the project

Install [PyCharm](https://www.jetbrains.com/pycharm/download/) if needed. Open PyCharm, choose **Open**, and select the `satellite-trail-id` repository folder. Open the existing folder rather than creating a new project around it.

On a fresh checkout, open PyCharm's Terminal tool window at the repository root and create the environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Skip creation and installation if this checkout already has a working environment.

## 2. Select the existing Python environment

Use the Python Interpreter selector in the status bar, or search Settings for **Interpreter**. Depending on PyCharm's version, the settings may be under **Python → Interpreter** or **Project Structure**.

Select an existing local interpreter. If it isn't listed, use **Add Interpreter** / **Add Local Interpreter** / **Custom**, then browse to:

```text
.venv/bin/python
```

Browse from the repository folder to this executable and choose that existing environment. On Windows, use `.venv\Scripts\python.exe`; the terminal examples here use a macOS/Linux shell. An interpreter is the Python executable that runs your program; the environment supplies its installed packages.

If imports appear unresolved, confirm this path before installing anything else. See [JetBrains' interpreter instructions](https://www.jetbrains.com/help/pycharm/configuring-python-interpreter.html).

## 3. Check the environment in PyCharm's terminal

Open the **Terminal** tool window. Ensure it is in the project folder, then run:

```sh
source .venv/bin/activate
python scripts/check_environment.py
```

This prints Python and library versions and available devices. The IDE interpreter and terminal activation are related settings but are not always synchronized; activation makes this terminal use the intended environment explicitly.

CPU is sufficient for the first exercise. No CUDA installation or real dataset download is needed.

## 4. Create a Run/Debug configuration

Choose **Run → Edit Configurations**, click **+**, and select **Python**.

| Setting | Value |
| --- | --- |
| Name | `Trail lesson: 20 steps` |
| Target type | **Module name**, rather than Script path |
| Module name | `trail_id.exercise` |
| Parameters | `--steps 20 --output runs/lesson-20` |
| Working directory | `$PROJECT_DIR$` (the repository root) |
| Python interpreter | The existing project `.venv/bin/python` |

Click **Apply**, then **OK**. Use the green Run button with this configuration selected. You don't need to activate the terminal environment for the IDE's Run button when the configuration already points at the correct interpreter.

The module target is equivalent to:

```sh
python -m trail_id.exercise --steps 20 --output runs/lesson-20
```

Use this configuration instead of running `exercise.py` as a standalone script, because it imports other files in its package. See [JetBrains' Python run configuration guide](https://www.jetbrains.com/help/pycharm/run-debug-configuration-python.html).

## 5. Inspect the output

After the program finishes, expand `runs/lesson-20` in PyCharm's Project window. Open `predictions.png` and `loss.png`. If generated files aren't listed, refresh the Project view, or open them through **File → Open**. Files under `runs/` are ignored by Git on purpose.

The prediction figure shows:

| Column | Meaning |
| --- | --- |
| Synthetic image | Artificial stars, noise, and sometimes a trail |
| Correct mask | White trail pixels and black background pixels |
| Predicted score | The model's output, displayed between zero and one |

The model receives the image when predicting. The loss function then compares the prediction with the mask. The mask is not an input to the model.

Other output files are `model.pt` (learned weights) and `exercise.json` (settings and loss history). Training loss is an error measure, not an accuracy percentage.

## 6. Read the code in this order

### `src/trail_id/synthetic.py`: the examples

`SyntheticTrails` is a PyTorch `Dataset`. It makes eight images, each 64 × 64 pixels. Six contain a trail and two contain no trail. The generator knows where it drew each line, so it can create the correct mask automatically.

`__len__` reports how many examples exist. `__getitem__` returns one image and its target mask. NumPy creates the arrays; `torch.from_numpy` converts them to PyTorch tensors.

Each example has shape `[1, 64, 64]`: channel, height, width. The added channel dimension represents grayscale brightness. The mask has the same shape but different meaning: trail labels instead of brightness.

### `src/trail_id/exercise.py`: the training loop

`DataLoader(..., batch_size=8)` groups all eight examples into tensors with shape `[8, 1, 64, 64]`: batch, channel, height, width. The script takes one batch and reuses it throughout the exercise.

`TinyUNet()` creates the network with random initial weights. `.to(args.device)` places the model and tensors on the selected device. `Adam(model.parameters(), lr=0.003)` configures the algorithm that changes the weights. Its learning rate controls the scale of updates.

The central loop is:

```python
optimizer.zero_grad()
loss = segmentation_loss(model(images), masks)
loss.backward()
optimizer.step()
```

1. **Clear gradients.** PyTorch normally accumulates them, so start this update with a clean gradient buffer.
2. **Predict and measure error.** `model(images)` predicts raw pixel scores (logits). The loss compares those predictions with the masks.
3. **Calculate gradients.** `backward()` calculates how the loss changes with each trainable weight. It does not itself update the weights.
4. **Update weights.** `step()` uses those gradients to change the model.

`loss.item()` extracts a regular Python number for logging. `model.train()` sets training behavior. Later, `model.eval()` selects evaluation behavior and `torch.inference_mode()` disables gradient tracking for predictions. This tiny model has no dropout or batch normalization, so switching modes has little practical effect here, but the pattern is important for other models.

The end of the script saves and reloads weights and checks that predictions still agree. These checkpoints do not include optimizer state or a full training-resume mechanism. Each invocation starts a new training run.

### `src/trail_id/model.py`: the network and loss

Convolutions learn local patterns. The encoder reduces resolution, the decoder restores it, and skip connections bring finer detail into the decoder. The model returns one score per pixel. A standard small U-Net is sufficient for this learning exercise.

The loss combines binary cross-entropy (trail/background errors) and soft Dice loss (mask overlap). This matters because a mostly black prediction could get high background accuracy while missing the trail.

`sigmoid()` maps logits into the zero-to-one range for visualization and the overlap calculation. These scores are not guaranteed calibrated probabilities.

## 7. Use the debugger to watch learning

1. Open `src/trail_id/exercise.py`.
2. Click the gutter beside `optimizer.zero_grad()` to set a breakpoint.
3. Launch the saved configuration with **Debug** (the bug icon).
4. When it pauses, inspect `images.shape`, `masks.shape`, and `step` in the debugger or Evaluate Expression tool.
5. Use **Step Over** to execute the loss line, then inspect `loss.item()`.
6. Step over `loss.backward()` and inspect `model.output.weight.grad` to see the computed gradients.
7. Step over `optimizer.step()` to perform the weight update.
8. Remove or mute the breakpoint and resume to let the run finish.

A breakpoint stops before its line executes. Use Step Over initially so you don't descend into PyTorch internals. Avoid evaluating `backward()` or `step()` manually in the debugger; they change program state.

See [JetBrains' breakpoint guide](https://www.jetbrains.com/help/pycharm/using-breakpoints.html). Shortcut keys depend on your selected keymap, so use the labeled debugger buttons at first.

## 8. Compare 20 and 120 steps

Duplicate the run configuration. Name the copy `Trail lesson: 120 steps` and change Parameters to:

```text
--steps 120 --output runs/lesson-120
```

Run it and compare the two sets of figures. Both start with the same seed and fresh weights. The 120-step run does not continue from step 20.

Look for clearer masks, fewer false responses around stars, and a lower loss. Exact values can vary across devices and library versions.

This exercise intentionally displays the same examples used in training. It proves the pipeline can learn those examples, not that it generalizes. Real-data training and untouched validation/test images come next.

## 9. Downloads and tests, still inside PyCharm

Use the integrated terminal with `.venv` activated:

```sh
python -m pytest -q
```

When you are ready for real images, the separate large download is:

```sh
python scripts/download_data.py --images
```

It is approximately 18 GB compressed and needs extra extraction space. A small application catalog is already downloaded. Jupyter is optional for this script-based exercise; if we add notebooks later, choose the same project environment for their kernel.

Keep lab work in a separate project/environment so its dependencies can evolve independently.

## Questions to answer before moving on

- Why are `images` and `masks` the same shape but different data?
- Which line computes gradients and which changes weights?
- Why is a low loss on these eight examples insufficient evidence of real-image performance?
- Why does the app need orbital matching even after the model detects a trail?
