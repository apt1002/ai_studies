# Plan

## Current

- [in progress] Lesson 3: a multilayer perceptron. Needs a hidden layer,
  a non-linear activation, and a lesson.

## Done

- [done] Lesson 1: scalar autograd. Engine in `crates/micrograd`, lesson
  in `lessons/01_autograd/README.md`, 19 tests plus a doctest.
- [done] Lesson 2: linear regression and gradient descent. Crate
  `crates/linear`, lesson in `lessons/02_linear/README.md`, 13 tests.

## Next

- [todo] Replace scalars with a tensor engine and matrix multiplication.
- [todo] Replace scalars with a tensor engine and matrix multiplication.
- [todo] Transformer language model.
- [todo] Reinforcement learning.
- [todo] Quantisation, mixture of experts, and looping.
- [todo] GPU work with Vulkan and OpenCL.
- [deferred] Generate a question-only workbook for future students. Each
  lesson's opening commit is tagged, so the artifact can be produced
  later if it proves worthwhile.

## Conventions

- Rust workspace in `crates/`; one crate per substantial exercise.
- Lessons and writing for the human reader in `lessons/NN_topic/`.
- Detailed agent notes in `agent-log.md`.
- Keep dependencies minimal; discuss any addition first.

## Version control

- `main` holds the course and the current exercise. It is red only for
  the lesson in progress. It is never force-pushed.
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

## Design notes

- `Op` owns forward and local backward rules, so `Graph` only stores.
- `Gradient<'a>` owns `Vec<f64>` and borrows `&Graph`, so one graph can
  support several gradients and there is no borrow conflict.
