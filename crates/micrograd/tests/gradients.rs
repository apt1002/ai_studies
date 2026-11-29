use micrograd::{Graph, ValueId};

/// Central finite-difference derivative of `build` with respect to its input.
///
/// This is a slow, approximate oracle. It is good for checking a local rule,
/// but not for training.
fn numeric_derivative(build: impl Fn(&mut Graph, ValueId) -> ValueId, x: f64) -> f64 {
    let h = 1e-6;
    let eval = |x: f64| {
        let mut graph = Graph::new();
        let input = graph.leaf(x);
        let output = build(&mut graph, input);
        graph.value(output)
    };
    (eval(x + h) - eval(x - h)) / (2.0 * h)
}

fn assert_close(actual: f64, expected: f64) {
    let tolerance = 1e-5 * expected.abs().max(1.0);
    assert!((actual - expected).abs() < tolerance, "actual {actual}, expected {expected}");
}

#[test]
fn leaf_has_value() {
    let mut graph = Graph::new();
    let x = graph.leaf(3.5);
    assert_eq!(graph.value(x), 3.5);
    assert_eq!(graph.grad(x), 0.0);
}

#[test]
fn addition_passes_gradient_to_both_parents() {
    let mut graph = Graph::new();
    let a = graph.leaf(1.0);
    let b = graph.leaf(2.0);
    let output = graph.add(a, b);
    graph.backward(output);
    assert_eq!(graph.value(output), 3.0);
    assert_eq!(graph.grad(a), 1.0);
    assert_eq!(graph.grad(b), 1.0);
}

#[test]
fn repeated_use_accumulates_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(3.0);
    let output = graph.mul(x, x);
    graph.backward(output);
    assert_close(graph.grad(x), 6.0);
}

#[test]
fn subtraction_gradient() {
    let derivative = numeric_derivative(|graph, x| {
        let c = graph.leaf(5.0);
        graph.sub(c, x)
    }, 2.0);
    assert_close(derivative, -1.0);

    let mut graph = Graph::new();
    let a = graph.leaf(2.0);
    let b = graph.leaf(5.0);
    let output = graph.sub(a, b);
    graph.backward(output);
    assert_close(graph.grad(a), 1.0);
    assert_close(graph.grad(b), -1.0);
}

#[test]
fn multiplication_gradient() {
    let mut graph = Graph::new();
    let a = graph.leaf(3.0);
    let b = graph.leaf(4.0);
    let output = graph.mul(a, b);
    graph.backward(output);
    assert_close(graph.grad(a), 4.0);
    assert_close(graph.grad(b), 3.0);
}

#[test]
fn division_gradient() {
    let derivative = numeric_derivative(|graph, x| {
        let numerator = graph.leaf(6.0);
        graph.div(numerator, x)
    }, 3.0);
    assert_close(derivative, -6.0 / 9.0);

    let mut graph = Graph::new();
    let a = graph.leaf(6.0);
    let b = graph.leaf(3.0);
    let output = graph.div(a, b);
    graph.backward(output);
    assert_close(graph.grad(a), 1.0 / 3.0);
    assert_close(graph.grad(b), -6.0 / 9.0);
}

#[test]
fn power_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(2.0);
    let output = graph.powf(x, 3.0);
    graph.backward(output);
    assert_close(graph.grad(x), 12.0);
}

#[test]
fn negation_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(7.0);
    let output = graph.neg(x);
    graph.backward(output);
    assert_close(graph.grad(x), -1.0);
}

#[test]
fn exponential_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(0.5);
    let output = graph.exp(x);
    graph.backward(output);
    assert_close(graph.grad(x), 0.5_f64.exp());
}

#[test]
fn logarithm_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(2.0);
    let output = graph.log(x);
    graph.backward(output);
    assert_close(graph.grad(x), 0.5);
}

#[test]
fn tanh_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(0.3);
    let output = graph.tanh(x);
    graph.backward(output);
    let expected = 1.0 - 0.3_f64.tanh().powi(2);
    assert_close(graph.grad(x), expected);
}

#[test]
fn relu_gradient() {
    let mut graph = Graph::new();
    let x = graph.leaf(-2.0);
    let output = graph.relu(x);
    graph.backward(output);
    assert_eq!(graph.grad(x), 0.0);

    let mut graph = Graph::new();
    let y = graph.leaf(2.0);
    let output = graph.relu(y);
    graph.backward(output);
    assert_eq!(graph.grad(y), 1.0);
}

#[test]
fn chain_rule_through_composition() {
    let derivative = numeric_derivative(|graph, x| {
        let w = graph.leaf(2.0);
        let b = graph.leaf(1.0);
        let wx = graph.mul(w, x);
        let z = graph.add(wx, b);
        graph.tanh(z)
    }, 0.25);
    assert_close(derivative, 2.0 * (1.0 - (1.5_f64).tanh().powi(2)));
}

#[test]
fn diamond_graph_counts_both_paths() {
    // y = x * x + x, so dy/dx = 2x + 1.
    let mut graph = Graph::new();
    let x = graph.leaf(3.0);
    let square = graph.mul(x, x);
    let output = graph.add(square, x);
    graph.backward(output);
    assert_close(graph.grad(x), 7.0);
}
