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
- No `origin` remote existed; only stale `refs/remotes/origin/*`. Remove
  them. Laptop pulls from `cod@sc3d:ai_studies`; pushes `apt1002` there.

## 2026-11-29 Version control decision

- Agreed: `main` = questions plus integration, red only for current
  lesson; `apt1002` = answers, rebased, force-with-lease.
- Closure is a fast-forward of `main` through `apt1002`, so answer commits
  become course history.
- Artifact question: deferred a `workbook` branch. Tag each lesson opening
  commit `lesson-NN-exercise`; keep answer diffs confined to exercise
  regions; generate the workbook later only if useful.
- No `origin` remote existed, only stale `refs/remotes/origin/*`. Remove
  them. Laptop pulls from `cod@sc3d:ai_studies` and pushes `apt1002`.
