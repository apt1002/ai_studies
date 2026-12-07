use micrograd::{Gradient, Graph};
use mlp::{Mlp, Parameters, Sample};

fn model() -> Mlp {
    Mlp::new(Parameters {
        input_weights: [0.8, -1.2],
        hidden_biases: [0.3, -0.4],
        output_weights: [0.7, -0.6],
        output_bias: 0.2,
    })
}

fn samples() -> [Sample; 5] {
    [-1.0_f64, -0.5, 0.0, 0.5, 1.0].map(|x| Sample { x, y: x * x })
}

fn assert_close(actual: f64, expected: f64) {
    let tolerance = 1e-6 * expected.abs().max(1.0);
    assert!((actual - expected).abs() < tolerance, "actual {actual}, expected {expected}");
}

#[test]
fn constant_model_loss_matches_hand_calculation() {
    let model = Mlp::new(Parameters {
        input_weights: [0.0; 2], hidden_biases: [0.0; 2],
        output_weights: [0.0; 2], output_bias: 2.0,
    });
    let samples = [Sample { x: -4.0, y: 1.0 }, Sample { x: 5.0, y: 3.0 }];
    assert_eq!(model.predict(-4.0), 2.0);
    assert_eq!(model.predict(5.0), 2.0);
    assert_eq!(model.loss(&samples), 1.0);
}

#[test]
fn graph_loss_matches_plain_loss() {
    let model = model();
    let samples = samples();
    let mut graph = Graph::new();
    let forward = model.forward(&mut graph, &samples);
    assert_close(graph.value(forward.loss), model.loss(&samples));
}

#[test]
fn every_parameter_gradient_matches_finite_differences() {
    let model = model();
    let samples = samples();
    let mut graph = Graph::new();
    let forward = model.forward(&mut graph, &samples);
    let gradient = Gradient::new(&graph, forward.loss);
    let p = model.parameters();
    let mut values = [
        p.input_weights[0], p.input_weights[1], p.hidden_biases[0], p.hidden_biases[1],
        p.output_weights[0], p.output_weights[1], p.output_bias,
    ];
    for (index, id) in forward.parameters.into_iter().enumerate() {
        let original = values[index];
        let h = 1e-6;
        values[index] = original + h;
        let plus = loss_from_values(values, &samples);
        values[index] = original - h;
        let minus = loss_from_values(values, &samples);
        values[index] = original;
        assert_close(gradient.grad(id), (plus - minus) / (2.0 * h));
    }
}

fn loss_from_values(values: [f64; 7], samples: &[Sample]) -> f64 {
    let parameters = Parameters {
        input_weights: [values[0], values[1]],
        hidden_biases: [values[2], values[3]],
        output_weights: [values[4], values[5]],
        output_bias: values[6],
    };
    Mlp::new(parameters).loss(samples)
}

#[test]
fn one_step_reduces_loss() {
    let mut model = model();
    let samples = samples();
    let before = model.loss(&samples);
    let after = model.step(&samples, 0.01);
    assert!(after < before, "loss went from {before} to {after}");
}

#[test]
#[should_panic(expected = "empty samples")]
fn empty_samples_are_rejected() {
    let _ = model().loss(&[]);
}
