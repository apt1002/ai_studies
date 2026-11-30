//! The model, one training step, and the loop around it.

use micrograd::{Graph, Gradient, ValueId};

use crate::{Dataset, Sample};

/// `y = weight * x + bias`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearModel {
    weight: f64,
    bias: f64,
}

impl LinearModel {
    /// A model whose parameters are both zero.
    pub fn zero() -> Self { Self { weight: 0.0, bias: 0.0 } }

    pub fn new(weight: f64, bias: f64) -> Self { Self { weight, bias } }

    pub fn weight(&self) -> f64 { self.weight }

    pub fn bias(&self) -> f64 { self.bias }

    /// The prediction for one input, without building a graph.
    pub fn predict(&self, x: f64) -> f64 { self.weight * x + self.bias }

    /// Mean squared error over a dataset, without building a graph.
    ///
    /// This is the number the training loop should drive down. The
    /// `forward` method builds the same quantity as a graph, so that it
    /// can be differentiated.
    pub fn loss(&self, dataset: &Dataset) -> f64 {
        let count = dataset.len() as f64;
        let squared_error: f64 = dataset
            .samples()
            .iter()
            .map(|Sample { x, y }| {
                let error = self.predict(*x) - y;
                error * error
            })
            .sum();
        squared_error / count
    }

    /// Builds the mean-squared-error graph for one dataset.
    ///
    /// The parameters are copied into fresh leaves, so the graph does not
    /// borrow the model. The returned [`Forward`] names the leaves that
    /// hold the gradients we want.
    // `self.weight` and `self.bias` are copied into leaves here.
    #[allow(unused_variables)]
    pub fn forward(&self, graph: &mut Graph, dataset: &Dataset) -> Forward {
        let recip_count = graph.leaf(1.0 / (dataset.len() as f64));
        let weight = graph.leaf(self.weight);
        let bias = graph.leaf(self.bias);
        let mut total = graph.leaf(0.0);
        for sample in dataset.samples() {
            let x = graph.leaf(sample.x);
            let y = graph.leaf(sample.y);
            let weight_times_x = graph.mul(weight, x);
            let predict = graph.add(weight_times_x, bias);
            let error = graph.sub(predict, y);
            let error2 = graph.mul(error, error);
            total = graph.add(total, error2)
        }
        let loss = graph.mul(total, recip_count);
        Forward {weight, bias, loss}
    }
}

/// The handles produced by [`LinearModel::forward`].
///
/// The values and gradients live in the [`Graph`] and in a
/// [`Gradient`](micrograd::Gradient) built from it, not here. This struct
/// only says which node is which.
#[derive(Clone, Copy, Debug)]
pub struct Forward {
    pub weight: ValueId,
    pub bias: ValueId,
    pub loss: ValueId,
}

/// How long to train and how far to step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    pub learning_rate: f64,
    pub steps: usize,
}

impl TrainConfig {
    pub fn new(learning_rate: f64, steps: usize) -> Self { Self { learning_rate, steps } }
}

/// The loss after each step, starting with the loss before any update.
#[derive(Clone, Debug, PartialEq)]
pub struct History {
    losses: Vec<f64>,
}

impl History {
    pub fn losses(&self) -> &[f64] { &self.losses }

    pub fn first_loss(&self) -> f64 { self.losses[0] }

    pub fn final_loss(&self) -> f64 { self.losses[self.losses.len() - 1] }

    pub fn len(&self) -> usize { self.losses.len() }

    pub fn is_empty(&self) -> bool { self.losses.is_empty() }
}

/// Trains `model` by gradient descent and returns the result.
///
/// Each step builds a fresh graph, differentiates it, and updates the
/// parameters.
///
/// A step whose loss or gradients are `NaN` or infinite is fatal, because
/// continuing would write `NaN` into the parameters and no later step can
/// undo it. The guard does not catch every bad learning rate: a rate can
/// make the loss grow enormous while staying finite. Watch the history.
///
/// # Panics
///
/// Panics if the dataset is empty or if a step is not finite. Either is
/// almost always a learning rate that is too large.
pub fn descend(model: LinearModel, dataset: &Dataset, config: TrainConfig) -> (LinearModel, History) {
    assert!(!dataset.is_empty(), "cannot train on an empty dataset");

    let mut model = model;
    let mut history = History { losses: Vec::with_capacity(config.steps + 1) };
    history.losses.push(model.loss(dataset));

    for step in 0..config.steps {
        let mut graph = Graph::new();
        let forward = model.forward(&mut graph, dataset);
        let gradient = Gradient::new(&graph, forward.loss);

        let loss = graph.value(forward.loss);
        let weight_gradient = gradient.grad(forward.weight);
        let bias_gradient = gradient.grad(forward.bias);

        assert!(
            loss.is_finite() && weight_gradient.is_finite() && bias_gradient.is_finite(),
            "non-finite step at step {step}: loss={loss}, \
             d(weight)={weight_gradient}, d(bias)={bias_gradient}. \
             Try a smaller learning rate.",
        );

        model.weight -= config.learning_rate * weight_gradient;
        model.bias -= config.learning_rate * bias_gradient;
        history.losses.push(model.loss(dataset));
    }

    (model, history)
}
