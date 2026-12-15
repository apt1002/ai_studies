# Plan

## Current

- [in progress] Lesson 5: MNIST digit classification with an MLP in Python
  and PyTorch. Exercise in `python/mnist_mlp`; guide in
  `lessons/05_mnist_mlp`.

## Next

- [todo] Transformer language model.
- [todo] Reinforcement learning.
- [todo] Quantisation, mixture of experts, and looping.
- [todo] GPU work with Vulkan and OpenCL.
- [deferred] Generate a question-only workbook for future students. Each
  lesson's opening commit is tagged, so the artifact can be produced
  later if it proves worthwhile.

## Conventions

- Rust workspace in `crates/`; one crate per substantial exercise.
- Python exercises use `.venv` and `requirements.txt`.
- Python exercises live in `python/`; one directory per exercise.
- Lessons and writing for the human reader in `lessons/NN_topic/`.
- Detailed agent notes in `agent-log.md`.
- Keep dependencies minimal; discuss any addition first.

## Version control

- `main` holds the course and the current exercise. It is red only for
  the lesson in progress. It is never force-pushed.
- `alex` holds Alex's answers. Review the final diff against `main` and
  integrate accepted work on `main`.
- `apt1002` holds Alistair's answers. It is rebased on `main`, never
  merged from it, and pushed with `--force-with-lease`.
- When a lesson is finished it is reviewed and `main` is fast-forwarded
  through `apt1002`.
- The opening commit of lesson `NN` is tagged `lesson-NN-exercise`. That
  tag is the clean, answer-free starting point for the lesson.
- Keep answer edits inside exercise regions so rebases stay clean.
- `AGENTS.md` is version-controlled and duplicates the `## Style`
  section of `~/AGENTS.md`. Edit both together.

## Toolchain

- Rust edition 2024, workspace resolver 3, Rust 1.85 or later.
- Python 3.14 with PyTorch 2.15 (CPU), torchvision 0.29 (CPU), NumPy 2.5,
  pytest, and ruff.
