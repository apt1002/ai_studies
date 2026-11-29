//! A small, dependency-free reverse-mode autograd engine.
//!
//! The engine is deliberately scalar: every value is an `f64`, and every
//! operation builds one node in a [`Graph`]. That keeps the mathematics
//! visible while we learn how gradients flow backwards through a
//! computation.
//!
//! Start with the [`Graph`] documentation, then see
//! `lessons/01_autograd/README.md` for the guided exercises.

mod graph;

pub use graph::{Gradient, Graph, ValueId};
