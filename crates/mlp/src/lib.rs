//! A two-neuron hidden layer, built from the scalar autograd engine.
//!
//! See `lessons/03_mlp/README.md` for the exercise.

use micrograd::{Gradient, Graph, ValueId};

/// One input and its target output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub x: f64,
    pub y: f64,
}

/// The seven trainable numbers in a two-neuron network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    pub input_weights: [f64; 2],
    pub hidden_biases: [f64; 2],
    pub output_weights: [f64; 2],
    pub output_bias: f64,
}

impl Parameters {
    fn values(self) -> [f64; 7] {
        [
            self.input_weights[0], self.input_weights[1],
            self.hidden_biases[0], self.hidden_biases[1],
            self.output_weights[0], self.output_weights[1], self.output_bias,
        ]
    }

    fn from_values(values: [f64; 7]) -> Self {
        Self {
            input_weights: [values[0], values[1]],
            hidden_biases: [values[2], values[3]],
            output_weights: [values[4], values[5]],
            output_bias: values[6],
        }
    }
}

/// A scalar-input network with two `tanh` hidden neurons and a linear output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mlp {
    parameters: Parameters,
}

impl Mlp {
    pub fn new(parameters: Parameters) -> Self { Self { parameters } }

    pub fn parameters(&self) -> Parameters { self.parameters }

    /// Predicts without building a graph.
    pub fn predict(&self, x: f64) -> f64 {
        let p = self.parameters;
        let hidden = [
            (p.input_weights[0] * x + p.hidden_biases[0]).tanh(),
            (p.input_weights[1] * x + p.hidden_biases[1]).tanh(),
        ];
        p.output_weights[0] * hidden[0] + p.output_weights[1] * hidden[1] + p.output_bias
    }

    /// Mean squared error, computed without a graph.
    ///
    /// # Panics
    ///
    /// Panics if `samples` is empty.
    pub fn loss(&self, samples: &[Sample]) -> f64 {
        assert!(!samples.is_empty(), "cannot compute loss on empty samples");
        samples.iter().map(|sample| (self.predict(sample.x) - sample.y).powi(2)).sum::<f64>()
            / samples.len() as f64
    }

    /// Builds the same mean squared error as a graph.
    ///
    /// Create one leaf per parameter and reuse those leaves for every
    /// sample. The returned handles identify the loss and its parameters.
    ///
    /// # Panics
    ///
    /// Panics if `samples` is empty.
    pub fn forward(&self, graph: &mut Graph, samples: &[Sample]) -> Forward {
        assert!(!samples.is_empty(), "cannot compute loss on empty samples");
        let p = self.parameters;
        let input_weight_0 = graph.leaf(p.input_weights[0]);
        let input_weight_1 = graph.leaf(p.input_weights[1]);
        let hidden_bias_0 = graph.leaf(p.hidden_biases[0]);
        let hidden_bias_1 = graph.leaf(p.hidden_biases[1]);
        let output_weight_0 = graph.leaf(p.output_weights[0]);
        let output_weight_1 = graph.leaf(p.output_weights[1]);
        let output_bias = graph.leaf(p.output_bias);

        let mut total = graph.leaf(0.0);
        for sample in samples {
            let x = graph.leaf(sample.x);
            let y = graph.leaf(sample.y);

            let weighted_0 = graph.mul(input_weight_0, x);
            let sum_0 = graph.add(weighted_0, hidden_bias_0);
            let hidden_0 = graph.tanh(sum_0);
            let output_0 = graph.mul(output_weight_0, hidden_0);

            let weighted_1 = graph.mul(input_weight_1, x);
            let sum_1 = graph.add(weighted_1, hidden_bias_1);
            let hidden_1 = graph.tanh(sum_1);
            let output_1 = graph.mul(output_weight_1, hidden_1);

            let sum = graph.add(output_0, output_1);
            let prediction = graph.add(sum, output_bias);
            let error = graph.sub(prediction, y);
            let squared_error = graph.mul(error, error);
            total = graph.add(total, squared_error);
        }

        let reciprocal_count = graph.leaf(1.0 / samples.len() as f64);
        let loss = graph.mul(total, reciprocal_count);
        Forward {
            parameters: [
                input_weight_0, input_weight_1, hidden_bias_0, hidden_bias_1,
                output_weight_0, output_weight_1, output_bias,
            ],
            loss,
        }
    }

    /// Takes one gradient descent step and returns the new loss.
    ///
    /// # Panics
    ///
    /// Panics if the samples are empty, the learning rate is not finite, or
    /// the loss or an update is not finite.
    pub fn step(&mut self, samples: &[Sample], learning_rate: f64) -> f64 {
        assert!(learning_rate.is_finite(), "non-finite learning rate");
        let mut graph = Graph::new();
        let forward = self.forward(&mut graph, samples);
        let gradient = Gradient::new(&graph, forward.loss);
        let mut values = self.parameters.values();
        assert!(graph.value(forward.loss).is_finite(), "non-finite loss");
        for (value, id) in values.iter_mut().zip(forward.parameters) {
            let derivative = gradient.grad(id);
            assert!(derivative.is_finite(), "non-finite gradient");
            *value -= learning_rate * derivative;
            assert!(value.is_finite(), "non-finite parameter update");
        }
        let candidate = Self::new(Parameters::from_values(values));
        let loss = candidate.loss(samples);
        assert!(loss.is_finite(), "non-finite updated loss");
        *self = candidate;
        loss
    }
}

/// Graph handles returned by [`Mlp::forward`].
#[derive(Clone, Copy, Debug)]
pub struct Forward {
    /// Parameter order: input weights, hidden biases, output weights, bias.
    pub parameters: [ValueId; 7],
    pub loss: ValueId,
}
