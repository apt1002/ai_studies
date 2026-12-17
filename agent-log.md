# Agent log

## 2026-11-29 Lesson 1 scaffold

- Created workspace `Cargo.toml`, crate `crates/micrograd`.
- Design: arena of `Node`s, `ValueId(usize)`, reverse insertion order for
  backward. No dependencies. Scalar f64 on purpose.
- `Op` carries parent `ValueId`s; `Node` carries cached `data` and `grad`.
  `local_backward` returns `Vec<(ValueId, f64)>`.
- Staged `todo!()` in all arms except `Add`, so the learner fills them in.
- Tests: literal gradient checks plus one finite-difference oracle per
  nonlinear op. `chain_rule_through_composition` passes with only `Add`
  and `Mul`; it is a useful early target.
- Warnings: `Op` fields are only read in the unfinished arms, hence
  `#[allow(dead_code)]` on the enum.
- Next: linear regression, then MLP, then tensor matmul.

## Why scalar first

- Keeps every local derivative visible; tensor version is bookkeeping.
- Arena IDs avoid Rc<RefCell<_>> and lifetimes; good Rust idiom lesson.

## 2026-11-29 Version control decision

- Agreed: `main` = questions plus integration, red only for current
  lesson; `apt1002` = answers, rebased, force-with-lease.
- Closure is a fast-forward of `main` through `apt1002`, so answer commits
  become course history.
- Artifact question: defer a `workbook` branch. Tag each lesson opening
  commit `lesson-NN-exercise`, keep answer diffs confined to exercise
  regions, and generate the workbook later only if useful.
- No bare repository needed: a non-bare remote is fine because Git refuses
  pushes to its checked-out branch. Verified on a scratch clone.
- Answer diffs should stay inside the `todo!()` arms and tests, so that
  rebasing onto a new lesson does not conflict.

## 2026-11-29 Edition 2024

- Switched workspace from edition 2021 / resolver 2 to edition 2024 /
  resolver 3 at Alistair's request. Toolchain is 1.85.1, which supports
  both. No source changes needed; tests still 3 pass, 11 fail.
- Note: 2024 changes `gen` to a keyword and adjusts some temporary
  lifetime and `unsafe` rules. Unlikely to affect this code.

## 2026-11-29 Backward contract

- My original doc claimed `backward` could be called twice and accumulate.
  It cannot: seeding with `+= 1.0` gave 18 instead of 12 for `y = x*x`
  at `x = 3`, because the second pass reuses stale intermediate grads.
- Kept `= 1.0` and documented one call per graph. Real accumulation would
  need to clear intermediates first.
- Documented that `leaf` does not distinguish parameters from inputs; the
  training loop decides which leaves to update.

## 2026-11-29 Restructure to Op + Gradient (accepted from Alistair)

- `main` fast-forwarded through `apt1002` first (`9b81f8f`), so the
  restructure builds on his Sub/Mul answer rather than fighting it.
- `Node` now holds `data` and `op` only. `Gradient<'a>` owns `Vec<f64>`.
- `Op::forward(read)` computes data; `Graph::push(op)` calls it.
- `Op::backward(output, output_gradient, read, accumulate)` pushes local
  derivatives. `output` is needed by Exp/Tanh.
- Borrow note: `&mut Graph` + closures reading and writing `graph.nodes`
  fails (E0500). `&Graph` + local `Vec<f64>` is the fix; prototype in
  `/tmp/proto` compiles.
- Remaining exercises: Div, Pow, Neg, Exp, Log, Tanh, Relu. 8 pass, 7 fail.
- New test `gradients_are_independent` exercises two `Gradient`s over one
  graph. `leaf_has_value` now checks `Gradient::new(&graph, x).grad(x)`
  == 1.
- Added doctest in `Graph` docs, so `Gradient` API is compile-checked.
- Lesson text rewritten for the new API.
- Corrected an overclaim: Relu *can* use `output > 0`; it agrees with
  `read(a) > 0` including at x == 0 and -0.0. The table still uses `read`
  merely for obviousness.

## 2026-11-30 Lesson 1 accepted

- Reviewed `apt1002` `b41580c`: all seven rules correct.
- Independent fuzz in `/tmp/review`: grid of 8x8 for binary ops, several
  points per unary, plus a deep chain using every rule. All pass.
  Tolerance 1e-4 relative; finite difference step 1e-6.
- `Div` reuses `output` for `-output * g / b`, which is correct and
  cheaper than `-read(a) * g / read(b)^2`. Documented it.
- Removed stale `#[allow(unused_variables)]` (output is now used by Div,
  Exp, Tanh). Tidied arms to single-line where they fit.
- Added `crates/micrograd/tests/fuzz.rs` (grid + deep chain). 19 tests,
  1 doctest.
- `main` fast-forwarded to b41580c, then polish committed on top.
- API usability note: `g.add(a, g.leaf(2.0))` does not borrow-check
  (E0499): `g` is borrowed mutably twice. Needs a temporary local.
  Consider accepting `f64` operands later, or accept the friction.

## 2026-11-30 Lesson 2 scaffold

- New crate `crates/linear` with `data`, `model`.
- Given to learner: dataset generator (LCG, deterministic), model with
  `predict`/`loss` in plain f64, `descend` loop, non-finite guard,
  `History`, example.
- Exercise: `LinearModel::forward` builds MSE graph.
- Thresholds tuned in `/tmp/l2` with reference implementation:
  exact data lr 0.1 for 300 steps -> loss < 1e-8; noisy 0.1 -> w within
  0.2, loss 3.06e-3.
- Guard lesson: at lr 2.0 loss reaches 1e287 finite, so guard does not
  fire. Renamed panic message from "diverged" to "non-finite step" to
  avoid overclaiming. Divergence test uses lr 3.0, which overflows.
  Critical lr for weight is 1/E[x^2] ~= 2.73; bias dynamics are slower.
- Borrow friction hit immediately: `graph.div(total, graph.leaf(n))`
  is E0499. Documented in lesson and agent log.
- 4 pass, 8 fail.

## 2026-11-30 Lesson 2 accepted

- Reviewed `apt1002` `9c05c1e`: `forward` correct. Full suite passes.
- Extra checks beyond tests: single sample (grads -18, -9) matches finite
  differences; singleton at x=0 gives dw=0, db=-6 (identifiability);
  empty dataset gives NaN loss, but `descend` rejects empty datasets.
- Alistair opted to keep repo `AGENTS.md`, byte-identical to the `##
  Style` section of `~/AGENTS.md`. Duplication accepted deliberately.
  Implication: edits must be made in both places; note in plan.
- Cleanup: removed stale `#[allow(unused_variables)]`; added semicolon and
  spaces in struct literal; added
  `a_lone_sample_at_zero_cannot_determine_the_weight`.
- Corrected a false claim in the lesson. I had written that shifted data
  makes the bias lag. Measurement: shifted [0,1) after 150 steps has
  w_err 0.028, b_err 0.015, so weight lags, not bias. Rewrote the
  paragraph as a conditioning/correlation point.
- Lesson 2 closed. 13 linear tests, 19 micrograd tests, 1 doctest.

## 2026-12-07 Lesson 3 scaffold

- Added `crates/mlp` with a fixed two-neuron tanh hidden layer and seven
  named parameters. `Mlp::predict`, `loss`, and `step` are supplied;
  `Mlp::forward` is the learner exercise.
- Added hand-calculated loss, graph agreement, all-parameter finite
  difference, and one-step descent tests. The graph tests intentionally
  fail at `todo!()` until the learner implements the exercise.
- Independently checked the chosen one-step case in Python: loss falls
  from 0.7118644308 to 0.6966026874 at learning rate 0.01.
- Cargo and rustc were installed after the scaffold was prepared. On
  `main`, `cargo check --workspace --all-targets --locked` passed, as did
  the 31 existing tests and one doctest. The 2 independent MLP tests
  passed, while its 3 graph tests failed only at the intended `todo!()`.
  `rustfmt` and `clippy` are absent; `git diff --check` and line-length
  checks pass.

## 2026-12-08 Lesson 3 accepted

- Reviewed the final `alex` tree against `main`, ignoring intermediate
  commits. `Mlp::forward` creates each parameter leaf once, reuses it
  across samples, applies `tanh` to both hidden neurons, and computes
  mean squared error. The returned parameter order is correct.
- In an archive of `alex`, all 36 tests and the doctest passed. Cargo
  check passed. Clippy and rustfmt are still unavailable.
- Integrated the answer on `main` with naming and spacing cleanup. The
  `alex` branch also contains an unrelated Emacs backup ignore rule;
  that change is outside the exercise and was not integrated.

## 2026-12-14 Lesson 4 scaffold

- Added `crates/tensor` with dense row-major `Tensor`, length validation,
  accessors, `get`, `broadcast_to`, `add`, and `matmul`.
- Exercise: implement private `broadcast_index` and public
  `Tensor::matmul`. `broadcast_to` and `add` are given in terms of
  `broadcast_index`, so one mapping helper covers both broadcasting and
  batched matmul batch offsets.
- Shapes align from right; dimension 1 repeats; rank 0 is a scalar.
  Matmul uses the last two dimensions, requires rank at least 2,
  broadcasts leading batch dimensions, and checks the inner dimension.
  This lesson is plain `f64`; autograd is not connected yet.
- The 14 integration tests give 4 passing and 10 failing at the two
  intended `todo!()` points on the scaffold. `cargo check --workspace
  --all-targets --locked` passes after updating `Cargo.lock`.
- A reference implementation in `/tmp/l4_check` passes all 14 tests.
  Hand-calculated matrix and broadcast-add outputs were cross-checked
  with Python.
- `rustfmt` and `clippy` are still unavailable. `git diff --check`,
  80-column comment/text, and 120-column code checks pass.
- Clarified the matmul formula in the Lesson 4 README: `b` is a flat
  index into the broadcast batch shape, and `left_batch`/`right_batch`
  come from `broadcast_index`. Corrected a bad count:
  `[2, 1, 4, 6] @ [1, 3, 6, 5]` has 2 x 3 = 6 matrix products, not
  4 x 6 = 12; 4, 6, and 5 are matrix dimensions.

## 2026-12-15 Lesson 4 accepted

- Reviewed the final `alex` tree against `main`, ignoring intermediate
  commits. `Tensor::matmul` splits each shape into batch dimensions and
  matrix rows/columns, checks rank and inner dimensions, broadcasts the
  batch shapes, maps each output batch through `broadcast_index`, and
  accumulates row-major products.
- Exhaustively checked `broadcast_index` against a stride-based
  reference over 2,910 source/target index pairs (ranks 0-3, sizes
  1-3). All match.
- In an archive of `alex`, all 50 workspace tests and the doctest
  passed. After integration, `cargo check --workspace --all-targets
  --locked` also passes.
- Integrated on `main` with cleanup: fixed the inner-dimension panic
  text (it said "dinner dimensions", which matched the test only because
  "dinner" contains "inner"), renamed the shape helper and loop
  variables, and tightened spacing. Updated the lesson README and
  removed the completed Lesson 4 item from `plan.md`.

## 2026-12-15 Python/PyTorch setup

- Created `.venv` with system Python 3.14.4 (pip 25.1.1).
- Installed `torch==2.15.0+cpu` from the PyTorch CPU index and
  `numpy==2.5.5` from PyPI. Used the CPU build because no NVIDIA GPU is
  present.
- Verified `torch.from_numpy`, autograd, and `pip check`; no broken
  requirements.
- Added `requirements.txt` with the direct Python dependencies, ignored
  `.venv/` and Python caches, and updated `plan.md` with an easier
  Python/PyTorch neural-network exercise before the transformer lesson.
- Added development tools at Alistair's request: `pytest==9.2.0` and
  `ruff==0.17.7`, pinned in `requirements.txt`.

## 2026-12-15 Lesson 5 scaffold

- Chose MNIST digit classification with a one-hidden-layer MLP as the
  tools-focused PyTorch exercise. Initially put code and tests alongside
  the guide in `lessons/05_mnist_mlp/`, but this was an unagreed policy
  change. Moved code and tests to `python/mnist_mlp/`; the guide remains
  in `lessons/05_mnist_mlp/README.md`, and `plan.md` now records one
  directory per Python exercise under `python/`.
- Installed and pinned `torchvision==0.29.2+cpu` (with Pillow as its
  dependency). MNIST is cached in `python/mnist_mlp/data/` and ignored
  by Git.
- Given code: normalized `load_datasets` (`ToTensor` plus MNIST mean/std
  normalization), deterministic subset `load_loaders`, Adam `fit`, and a
  runnable `main`. Exercise regions: `MnistMlp.__init__/forward`,
  `train_epoch`, and `evaluate`.
- Demo defaults: 10,000 train / 2,000 test samples, batch 128, hidden
  128, Adam lr 0.003, 3 epochs. Tests use 4,096 / 1,024, hidden 64,
  lr 0.005, 3 epochs, and requires accuracy > 0.88.
- On the scaffold, 1 test passes and 4 fail at `NotImplementedError`;
  `ruff check` passes. A reference implementation in `/tmp/l5_ref`
  passes all 5 tests in ~9s; the demo reaches 0.9295 accuracy in ~17s.

## 2026-12-17 Lesson 5 accepted

- Reviewed the final `alex` tree against `main`, ignoring intermediate
  commits. The model, training loop, and evaluation loop are correct;
  all 5 tests and `ruff check` pass in an archive of `alex`.
- Integrated the implementation with cleanup. `evaluate` now returns a
  Python `float` rather than a 0-d tensor, and the supplied `fit`/`main`
  structure was restored after an out-of-scope epoch-0 logging change.
- Left out the unrelated Emacs `*~` ignore rule and the standalone
  `show-images.py` helper because they are outside the exercise regions.
- Updated the lesson README and removed the completed Lesson 5 item from
  `plan.md`.
