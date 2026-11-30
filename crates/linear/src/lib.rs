//! Linear regression by gradient descent, built on `micrograd`.
//!
//! A [`LinearModel`] predicts `y = weight * x + bias`. Training
//! deliberately rebuilds a fresh [`micrograd::Graph`] for every step:
//!
//! ```text
//! copy parameters into leaves
//! build the loss graph
//! differentiate
//! read the parameter gradients
//! update the parameters
//! drop the graph
//! ```
//!
//! See `lessons/02_linear/README.md` for the guided exercises.

mod data;
mod model;

pub use data::{line, Dataset, Sample};
pub use model::{descend, History, LinearModel, TrainConfig};
