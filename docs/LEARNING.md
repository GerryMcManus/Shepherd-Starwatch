# Your first sessions

The aim is to learn how training works, not just execute a script. There is no need to understand the full U-Net before running the first exercise.

For your preferred editor, begin with [the PyCharm walkthrough](PYCHARM_GUIDE.md). It uses the current project location, the existing environment, and saved Run/Debug configurations for the same exercises below.

## Session 1: run and inspect (1–2 hours)

1. Read the README setup section and check the environment.
2. Run `trail-exercise --steps 120`.
3. Compare synthetic images, masks, and predictions.
4. Read the saved loss history. Explain why lower training loss alone is not proof of performance on new images.

The images and trails here are artificially generated. They are deliberately easier than real telescope observations.

## Session 2: tensors and batches (2–3 hours)

Read the tensors and datasets sections of the official PyTorch basics tutorial.

Then open `synthetic.py`. One example has shape `[1, 64, 64]`: one grayscale channel, height, width. The loader stacks eight examples into `[8, 1, 64, 64]`.

Exercises:

- Print image/mask shapes and min/max values before training.
- Find the background-only image and show that its target mask is empty.
- Change the batch size, preserving the meaning of the dimensions.

## Session 3: the training loop (2–3 hours)

Read `exercise.py` and locate:

1. `model(images)`: predict pixel scores called logits.
2. `segmentation_loss(...)`: measure the mismatch to the target.
3. `optimizer.zero_grad()`: clear gradients from the preceding update.
4. `loss.backward()`: calculate gradients.
5. `optimizer.step()`: update weights.

`sigmoid()` converts logits to values between zero and one. These outputs are model scores; do not treat them as calibrated certainty. BCE uses the logits directly. Dice measures overlap and helps address sparse foreground pixels.

Exercises:

- Compare 20 versus 120 training steps in different output folders.
- Change the learning rate once and record what changes.
- Explain `model.train()`, `model.eval()`, and `torch.inference_mode()`.
- Locate the checkpoint save/reload verification.

## Session 4: the model (2–3 hours)

Read `model.py`. A convolution learns local visual patterns. Pooling reduces resolution. The decoder restores resolution. Skip connections bring finer detail from the encoder into the decoder.

This is an established small U-Net architecture, not a new architecture. Understanding and training it is a worthwhile contribution.

## Session 5: real-data inspection (3–5 hours)

Download and inspect the ASTA archive when ready for its size. Confirm the label convention, image scale, and whether the released splits are usable. Do not assume images provide observation metadata just because they originated from telescope FITS files.

Next work to implement:

- Build a manifest containing source exposure ID, image path, mask path, and split.
- Split by source exposure before extracting patches. Nearby exposures of the same scene may also need grouping for a stronger evaluation.
- Verify image/mask alignment after every spatial transformation.
- Keep both positive and background patches without allowing background to dominate learning.
- Use validation data to choose settings and leave the test set untouched.
- Compare real-image performance to a simple line-detection baseline.

## What a useful experiment records

Data version, split membership, preprocessing, seed, architecture, learning rate, number of epochs, checkpoint selection, device, runtime, and evaluation results. Include failed experiments and inspected examples. Separate results on training data, synthetic data, and unseen real images.

Only after that should we connect the mask to line fitting, sky coordinates, and satellite predictions.
