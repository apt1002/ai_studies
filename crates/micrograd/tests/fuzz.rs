//! Independent finite-difference checks over a spread of inputs.
//!
//! The hand-written tests check one or two points per rule. These sweep a
//! grid, including negative values, fractions, and a deep composition.

use micrograd::{Gradient, Graph, ValueId};

const H: f64 = 1e-6;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-4 * b.abs().max(1.0)
}

fn check_binary(
    name: &str,
    op: fn(&mut Graph, ValueId, ValueId) -> ValueId,
) {
    let points = [-3.0, -1.5, -0.7, 0.3, 0.9, 1.7, 2.5, 4.0];
    for &x in &points {
        for &y in &points {
            let mut graph = Graph::new();
            let a = graph.leaf(x);
            let b = graph.leaf(y);
            let output = op(&mut graph, a, b);
            let gradient = Gradient::new(&graph, output);
            let eval = |x: f64, y: f64| {
                let mut graph = Graph::new();
                let a = graph.leaf(x);
                let b = graph.leaf(y);
                let output = op(&mut graph, a, b);
                graph.value(output)
            };
            let dx = (eval(x + H, y) - eval(x - H, y)) / (2.0 * H);
            let dy = (eval(x, y + H) - eval(x, y - H)) / (2.0 * H);
            let (gx, gy) = (gradient.grad(a), gradient.grad(b));
            assert!(close(gx, dx), "{name} d/dx at ({x}, {y}): {gx} vs {dx}");
            assert!(close(gy, dy), "{name} d/dy at ({x}, {y}): {gy} vs {dy}");
        }
    }
}

fn check_unary(
    name: &str,
    op: fn(&mut Graph, ValueId) -> ValueId,
    points: &[f64],
) {
    for &x in points {
        let mut graph = Graph::new();
        let a = graph.leaf(x);
        let output = op(&mut graph, a);
        let gradient = Gradient::new(&graph, output);
        let eval = |x: f64| {
            let mut graph = Graph::new();
            let a = graph.leaf(x);
            let output = op(&mut graph, a);
            graph.value(output)
        };
        let dx = (eval(x + H) - eval(x - H)) / (2.0 * H);
        let actual = gradient.grad(a);
        assert!(close(actual, dx), "{name} d/dx at {x}: {actual} vs {dx}");
    }
}

#[test]
fn binary_ops_match_finite_differences() {
    check_binary("add", |graph, a, b| graph.add(a, b));
    check_binary("sub", |graph, a, b| graph.sub(a, b));
    check_binary("mul", |graph, a, b| graph.mul(a, b));
    check_binary("div", |graph, a, b| graph.div(a, b));
}

#[test]
fn unary_ops_match_finite_differences() {
    check_unary("neg", |graph, a| graph.neg(a), &[-3.0, -0.1, 0.4, 2.0]);
    check_unary("exp", |graph, a| graph.exp(a), &[-3.0, -0.5, 0.0, 0.5, 2.0]);
    check_unary("log", |graph, a| graph.log(a), &[0.05, 0.3, 1.0, 2.0, 7.0]);
    check_unary("tanh", |graph, a| graph.tanh(a), &[-3.0, -0.4, 0.0, 0.4, 3.0]);
    check_unary("relu", |graph, a| graph.relu(a), &[-3.0, -0.4, 0.4, 3.0]);
    check_unary("pow3", |graph, a| graph.powf(a, 3.0), &[-2.0, -0.5, 0.5, 2.0]);
    check_unary("sqrt", |graph, a| graph.powf(a, 0.5), &[0.25, 1.0, 4.0, 9.0]);
}

/// A deep composition that uses every rule, returning the input as well so
/// the test can differentiate with respect to it.
fn deep(x: f64) -> (Graph, ValueId, ValueId) {
    let mut graph = Graph::new();
    let a = graph.leaf(x);
    let b = graph.leaf(0.7);
    let p = graph.mul(a, b);
    let q = graph.tanh(p);
    let r = graph.exp(q);
    let two = graph.leaf(2.0);
    let denominator = graph.add(a, two);
    let s = graph.div(r, denominator);
    let ss = graph.mul(s, s);
    let one = graph.leaf(1.0);
    let inside = graph.add(ss, one);
    let t = graph.log(inside);
    let u = graph.powf(t, 1.5);
    let threshold = graph.leaf(0.3);
    let shifted = graph.sub(u, threshold);
    let v = graph.relu(shifted);
    let w = graph.neg(v);
    (graph, w, a)
}

#[test]
fn deep_chain_matches_finite_differences() {
    let (graph, output, a) = deep(0.6);
    let gradient = Gradient::new(&graph, output);
    let (plus, plus_output, _) = deep(0.6 + H);
    let (minus, minus_output, _) = deep(0.6 - H);
    let dx = (plus.value(plus_output) - minus.value(minus_output)) / (2.0 * H);
    let actual = gradient.grad(a);
    assert!(close(actual, dx), "deep chain: {actual} vs {dx}");
}
