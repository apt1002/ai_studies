//! The computation graph behind [`Graph`].
//!
//! A graph is an append-only arena of nodes. Every node stores a value, a
//! gradient, and the operation that produced it. Because an operation can
//! only refer to values that already exist, a node's parents always have
//! smaller indices than the node itself. Insertion order is therefore a
//! topological order, and reverse insertion order is a valid order for
//! backpropagation.

/// A handle to one value in a [`Graph`].
///
/// Handles are cheap to copy. A handle is only meaningful for the graph
/// that created it; using it with another graph may panic or refer to the
/// wrong value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(usize);

struct Node {
    data: f64,
    grad: f64,
    op: Op,
}

/// The operation that produced a node, and therefore the recipe for its
/// local derivative.
#[derive(Clone, Copy, Debug)]
// These fields are read by the derivative rules in the exercises.
#[allow(dead_code)]
enum Op {
    Leaf,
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

/// A scalar computation graph that can differentiate itself.
///
/// Values are `f64`s, and every operation creates a new node. A typical
/// training step builds a fresh graph, calls [`Graph::backward`], reads the
/// gradients of the leaves, and then updates the parameters outside the
/// graph:
///
/// ```ignore
/// let mut graph = Graph::new();
/// let w = graph.leaf(0.5);
/// let x = graph.leaf(2.0);
/// let y = graph.leaf(3.0);
/// let prediction = graph.mul(w, x);
/// let error = graph.sub(prediction, y);
/// let loss = graph.mul(error, error);
/// graph.backward(loss);
/// let step = 0.1 * graph.grad(w);
/// ```
///
/// Each training step gets a fresh graph. Within one graph, gradients
/// accumulate across paths: a value used twice receives the sum of both
/// contributions. Call `backward` once per graph; a second call would
/// reuse the first pass's intermediate gradients.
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
    pub fn leaf(&mut self, data: f64) -> ValueId {
        self.push(Node { data, grad: 0.0, op: Op::Leaf })
    }

    pub fn value(&self, id: ValueId) -> f64 { self.nodes[id.0].data }

    pub fn grad(&self, id: ValueId) -> f64 { self.nodes[id.0].grad }

    pub fn len(&self) -> usize { self.nodes.len() }

    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    pub fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let data = self.value(a) + self.value(b);
        self.push(Node { data, grad: 0.0, op: Op::Add(a, b) })
    }

    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let data = self.value(a) - self.value(b);
        self.push(Node { data, grad: 0.0, op: Op::Sub(a, b) })
    }

    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let data = self.value(a) * self.value(b);
        self.push(Node { data, grad: 0.0, op: Op::Mul(a, b) })
    }

    pub fn div(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let data = self.value(a) / self.value(b);
        self.push(Node { data, grad: 0.0, op: Op::Div(a, b) })
    }

    pub fn powf(&mut self, base: ValueId, exponent: f64) -> ValueId {
        let data = self.value(base).powf(exponent);
        self.push(Node { data, grad: 0.0, op: Op::Pow(base, exponent) })
    }

    pub fn neg(&mut self, a: ValueId) -> ValueId {
        let data = -self.value(a);
        self.push(Node { data, grad: 0.0, op: Op::Neg(a) })
    }

    pub fn exp(&mut self, a: ValueId) -> ValueId {
        let data = self.value(a).exp();
        self.push(Node { data, grad: 0.0, op: Op::Exp(a) })
    }

    pub fn log(&mut self, a: ValueId) -> ValueId {
        let data = self.value(a).ln();
        self.push(Node { data, grad: 0.0, op: Op::Log(a) })
    }

    pub fn tanh(&mut self, a: ValueId) -> ValueId {
        let data = self.value(a).tanh();
        self.push(Node { data, grad: 0.0, op: Op::Tanh(a) })
    }

    pub fn relu(&mut self, a: ValueId) -> ValueId {
        let data = self.value(a).max(0.0);
        self.push(Node { data, grad: 0.0, op: Op::Relu(a) })
    }

    /// Backpropagates from `output`, which is normally a scalar loss.
    ///
    /// The seed gradient is 1, because `d(output)/d(output) = 1`. Nodes are
    /// visited in reverse insertion order, so every node's gradient is
    /// complete before it is passed on to its parents.
    pub fn backward(&mut self, output: ValueId) {
        self.nodes[output.0].grad = 1.0;
        for index in (0..=output.0).rev() {
            let contributions = self.local_backward(ValueId(index));
            for (parent, grad) in contributions {
                self.nodes[parent.0].grad += grad;
            }
        }
    }

    /// Returns `(parent, d(output)/d(parent))` for every parent of `id`.
    ///
    /// `d(output)/d(parent)` is the local derivative multiplied by the
    /// downstream gradient `node.grad`. Contributions from a value that is
    /// used more than once are summed by the caller.
    fn local_backward(&self, id: ValueId) -> Vec<(ValueId, f64)> {
        let node = &self.nodes[id.0];
        let g = node.grad;
        match node.op {
            Op::Leaf => Vec::new(),
            Op::Add(a, b) => vec![(a, g), (b, g)],
            Op::Sub(a, b) => vec![(a, g), (b, -g)],
            Op::Mul(a, b) => vec![(a, self.value(b) * g), (b, self.value(a) * g)],
            Op::Div(..) => todo!("division"),
            Op::Pow(..) => todo!("power"),
            Op::Neg(..) => todo!("negation"),
            Op::Exp(..) => todo!("exponential"),
            Op::Log(..) => todo!("logarithm"),
            Op::Tanh(..) => todo!("hyperbolic tangent"),
            Op::Relu(..) => todo!("rectified linear unit"),
        }
    }

    fn push(&mut self, node: Node) -> ValueId {
        let id = ValueId(self.nodes.len());
        self.nodes.push(node);
        id
    }
}
