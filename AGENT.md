# OSSL-Classification Agent Notes

## Current baseline

- This directory is a nested Git repository. Run Git commands from
  `/home/dell/ltl/OSSL-Classification` or use `git -C` with that path.
- The current baseline is commit `fdf7a70` (`删除unmask KL loss其它相关代码，只保留损失函数`).
  The worktree may contain user changes; preserve unrelated changes and do not
  create commits unless explicitly requested.
- Treat source, logs, checkpoints, and the active configuration as the source
  of truth. Historical notes and output-directory names do not establish the
  current model or experiment semantics.

## Model routing

- `models/build_model.py` always constructs the teacher with
  `adapter_open_clip(args)`. The teacher path is OpenCLIP only and uses its
  zero-shot branch for pseudo-label inference.
- `adapter_radio` is a student-only option: it uses RADIO as the visual
  backbone, AdaptFormer blocks, and a trainable linear projection into the
  CLIP text space.
- `models/radio_utils.py` remains because it supports the RADIO student.

## Active training objective

- The active `train()` path uses supervised and pseudo-label cross-entropy on
  weak and strong views. Unlabeled rows contribute hard pseudo-label CE only
  when `mask` selects them.
- If `mask.sum() == 0`, the unlabeled weak/strong views are omitted from the
  student forward. This is intentional and should be preserved when changing
  the loss path.
- Teacher logits are computed under `torch.no_grad()` for candidate-label
  selection and pseudo-label generation; they are not optimized by the
  student optimizer.

## Pseudo-label cache

- Pseudo-labels are stored under `datasets/{dataset}/` using
  `pseudo_labels_lbl{lbl_percent}_novel{novel_percent}_split{split_id}.pkl`.

## Verification boundaries

- Use `/home/dell/anaconda3/envs/LAST-ViT/bin/python` for PyTorch checks.
- Prefer focused source checks, `py_compile`, `bash -n`, and numerical/gradient
  checks for narrow changes. CUDA initialization has failed with error 304 in
  previous runs, so CPU/static checks must not be reported as completed GPU
  training validation.
- Local pretrained assets should be used explicitly. Do not turn a missing
  checkpoint into a hidden network download.
- Before changing routing or loss behavior, inspect active call sites and
  compare the exact configuration and logs. Do not infer causality from stale
  docstrings or unrelated runs.
