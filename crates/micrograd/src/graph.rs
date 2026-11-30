//! The computation graph behind [`Graph`].
//!
//! A graph is an append-only arena of nodes. Each node stores a value and
//! the operation that produced it. Because an operation can only refer to
//! values that already exist, a node's parents always have smaller indices
//! than the node itself. Insertion order is therefore a topological order,
//! and reverse insertion order is a valid order for backpropagation.
//!
//! Gradients are not stored in the graph. A [`Gradient`] is a separate,
//! immutable view that holds one derivative per node. That means one graph
//! can support several gradients, for example one per loss.

/// A handle to one value in a [`Graph`].
///
/// Handles are cheap to copy. A handle is only meaningful for the graph
/// that created it; using it with another graph may panic or refer to the
/// wrong value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(usize);

struct Node {
    data: f64,
    op: Op,
}

/// The operation that produced a node.
///
/// An operation knows how to compute its value from its inputs
/// ([`Op::forward`]) and how to push its output gradient back to those
/// inputs ([`Op::backward`]). It never touches the graph, so each rule can
/// be read and tested on its own.
#[derive(Clone, Copy, Debug)]
enum Op {
    Leaf(f64),
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Div(ValueId, ValueId),
    Pow(ValueId, f64),
    Neg(ValueId),
    Exp(ValueId),
    Log(ValueId),
    Tanh(ValueId),
    Relu(ValueId),
}

impl Op {
    /// Computes the value of this operation.
    ///
    /// `read` returns the value of an input. It is only called for
    /// non-leaf operations.
    fn forward(&self, read: impl Fn(ValueId) -> f64) -> f64 {
        match *self {
            Op::Leaf(data) => data,
            Op::Add(a, b) => read(a) + read(b),
            Op::Sub(a, b) => read(a) - read(b),
            Op::Mul(a, b) => read(a) * read(b),
            Op::Div(a, b) => read(a) / read(b),
            Op::Pow(a, n) => read(a).powf(n),
            Op::Neg(a) => -read(a),
            Op::Exp(a) => read(a).exp(),
            Op::Log(a) => read(a).ln(),
            Op::Tanh(a) => read(a).tanh(),
            Op::Relu(a) => read(a).max(0.0),
        }
    }

    /// Pushes the output gradient back to the inputs of this operation.
    ///
    /// `output` is this node's value, which `exp` and `tanh` reuse.
    /// `output_gradient` is `d(loss)/d(this node)`. `read` returns an
    /// input's value. `accumulate(parent, contribution)` adds
    /// `contribution` to the parent's gradient; addition is needed
    /// because a value may be used more than once.
    // `output` is read by the `exp` and `tanh` rules.
    #[allow(unused_variables)]
    fn backward(
        &self,
        output: f64,
        output_gradient: f64,
        read: impl Fn(ValueId) -> f64,
        mut accumulate: impl FnMut(ValueId, f64),
    ) {
        let g = output_gradient;
        match *self {
            Op::Leaf(_) => {}
            Op::Add(a, b) => {
                accumulate(a, g);
                accumulate(b, g);
            }
            Op::Sub(a, b) => {
                accumulate(a, g);
                accumulate(b, -g);
            }
            Op::Mul(a, b) => {
                accumulate(a, read(b) * g);
                accumulate(b, read(a) * g);
            }
            Op::Div(a, b) => {
                let g_over_b = g / read(b);
                accumulate(a, g_over_b);
                accumulate(b, -output * g_over_b);
            },
            Op::Pow(a, n) => {
                accumulate(a, n * read(a).powf(n - 1.0) * g);
            },
            Op::Neg(a) => {
                accumulate(a, -g);
            },
            Op::Exp(a) => {
                accumulate(a, output * g);
            },
            Op::Log(a) => {
                accumulate(a, g / read(a));
            },
            Op::Tanh(a) => {
                accumulate(a, (1.0 - output * output) * g);
            },
            Op::Relu(a) => {
                accumulate(a, if read(a) > 0.0 { g } else { 0.0 });
            },
        }
    }
}

/// A scalar computation graph that can differentiate itself.
///
/// Values are `f64`s, and every operation creates a new node. A typical
/// training step builds a fresh graph, computes a [`Gradient`], reads the
/// gradients of the leaves, and then updates the parameters outside the
/// graph:
///
/// ```
/// use micrograd::{Gradient, Graph};
///
/// let mut graph = Graph::new();
/// let w = graph.leaf(0.5);
/// let x = graph.leaf(2.0);
/// let y = graph.leaf(3.0);
/// let prediction = graph.mul(w, x);
/// let error = graph.sub(prediction, y);
/// let loss = graph.mul(error, error);
/// let gradient = Gradient::new(&graph, loss);
/// let step = 0.1 * gradient.grad(w);
/// # let _ = step;
/// ```
///
/// Parameters and inputs are both just leaves. Which of them the training
/// loop updates is a convention, not a property of the graph.
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    pub fn new() -> Self { Self::default() }

    /// Creates a leaf, normally a parameter or an input value.
    pub fn leaf(&mut self, data: f64) -> ValueId { self.push(Op::Leaf(data)) }

    pub fn value(&self, id: ValueId) -> f64 { self.nodes[id.0].data }

    pub fn len(&self) -> usize { self.nodes.len() }

    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    pub fn add(&mut self, a: ValueId, b: ValueId) -> ValueId { self.push(Op::Add(a, b)) }

    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId { self.push(Op::Sub(a, b)) }

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId { self.push(Op::Mul(a, b)) }

    pub fn div(&mut self, a: ValueId, b: ValueId) -> ValueId { self.push(Op::Div(a, b)) }

    pub fn powf(&mut self, base: ValueId, exponent: f64) -> ValueId { self.push(Op::Pow(base, exponent)) }

    pub fn neg(&mut self, a: ValueId) -> ValueId { self.push(Op::Neg(a)) }

    pub fn exp(&mut self, a: ValueId) -> ValueId { self.push(Op::Exp(a)) }

    pub fn log(&mut self, a: ValueId) -> ValueId { self.push(Op::Log(a)) }

    pub fn tanh(&mut self, a: ValueId) -> ValueId { self.push(Op::Tanh(a)) }

    pub fn relu(&mut self, a: ValueId) -> ValueId { self.push(Op::Relu(a)) }

    fn push(&mut self, op: Op) -> ValueId {
        let data = op.forward(|id| self.value(id));
        let id = ValueId(self.nodes.len());
        self.nodes.push(Node { data, op });
        id
    }
}

/// The derivative of one output with respect to every node in a [`Graph`].
///
/// A gradient borrows the graph immutably, so several gradients can exist
/// at once. Nodes are visited in reverse insertion order, so every node's
/// gradient is complete before it is passed on to its parents.
pub struct Gradient<'a> {
    graph: &'a Graph,
    nodes: Vec<f64>,
}

impl<'a> Gradient<'a> {
    /// Backpropagates from `output`, which is normally a scalar loss.
    ///
    /// The seed gradient is 1, because `d(output)/d(output) = 1`.
    pub fn new(graph: &'a Graph, output: ValueId) -> Self {
        let mut nodes = vec![0.0; graph.len()];
        nodes[output.0] = 1.0;
        for index in (0..=output.0).rev() {
            let node = &graph.nodes[index];
            node.op.backward(node.data, nodes[index], |parent| graph.value(parent), |parent, contribution| {
                nodes[parent.0] += contribution;
            });
        }
        Self { graph, nodes }
    }

    pub fn value(&self, id: ValueId) -> f64 { self.graph.value(id) }

    pub fn grad(&self, id: ValueId) -> f64 { self.nodes[id.0] }
}
