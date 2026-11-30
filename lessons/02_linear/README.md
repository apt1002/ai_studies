# Lesson 2: Linear regression by gradient descent

Lesson 1 gave us derivatives. This lesson uses them to learn something.

We will fit `y = weight * x + bias` to a set of points by repeatedly
nudging `weight` and `bias` in the direction that reduces the loss. That
is gradient descent, and the recipe does not change when the model grows
into a transformer.

## The training step

Every step has the same five parts:

```text
copy the parameters into fresh graph leaves
build the loss as a graph
differentiate
read the parameter gradients
update the parameters
```

The graph is thrown away afterwards. Only `weight` and `bias` survive, as
plain `f64`s in `LinearModel`. This is the separation we discussed after
Lesson 1: the graph is the transient state of one step, and the model is
the state that persists.

`descend` already implements the loop, including a guard against `NaN` and
infinities. Your job is the middle: building the loss graph.

## The loss

Mean squared error over `n` samples:

```text
loss = (1/n) * sum over samples of (weight*x + bias - y)^2
```

That is one chain of ordinary operations, and Lesson 1 already gives you
every derivative you need. The only new ideas are the sum, the mean, and
the fact that all the samples share the same parameter leaves.

## Your task

Implement `LinearModel::forward` in `crates/linear/src/model.rs`. It
should build the graph and return a `Forward` naming three nodes:

- `weight`: the leaf holding `self.weight`
- `bias`: the leaf holding `self.bias`
- `loss`: the mean-squared-error node

Then run:

```console
cargo test -p linear
```

Eight tests fail at the moment. The useful ones to watch are
`loss_gradient_matches_finite_differences`, which checks your graph
against a numerical derivative, and
`exact_data_converges_to_the_true_parameters`, which checks that descent
actually finds the right line.

You can also watch it learn:

```console
cargo run -p linear --example fit_a_line
```

## Hints

- Create the parameter leaves once, outside the loop over samples. Every
  sample must use the same nodes, or gradients will not accumulate
  correctly.
- Start the sum at zero. One clean way to build a sum over a variable
  number of samples is to begin with `let mut total = graph.leaf(0.0);`
  and then `total = graph.add(total, term)` inside the loop. Each step
  creates a new node, and the final `total` is the sum.
- Divide by `n` at the end to get the mean. Dividing by a constant is a
  `graph.div` with a leaf holding `n`, or a `graph.mul` by `1.0 / n`.
- An independent `f64` mean-squared-error already exists as
  `LinearModel::loss`. Your graph must agree with it. That is why one
  test compares them.
- Watch out for `graph.add(a, graph.leaf(2.0))`: `graph` would be
  borrowed mutably twice and will not compile. Bind the constant to a
  local first.

## What the tests cannot see

Two things are worth knowing even though no test checks them.

First, the non-finite guard catches overflow to `inf` and `NaN`, not a
learning rate that is merely too large. At `learning_rate = 2.0` the loss
on the test data reaches about `1e287` while staying finite. If you try
that, the numbers become nonsensical long before the guard fires. The
history is the honest signal.

Second, the bias matters more than it looks. Data with `x` spread evenly
around zero makes the weight easy to learn and the bias harder, because
the bias gradient is the average error. Try fitting data with `x` in
`[0, 1]` instead of `[-1, 1]` and watch the bias lag.

## Why this is not yet a neural network

It is a neural network with one linear unit and no hidden layer. The step
from here to a multilayer perceptron is a hidden layer with a non-linear
activation, and the chain rule doing exactly what it does now, one layer
deeper.

## Questions to answer yourself

1. Why must the parameter leaves be created once, rather than per sample?
2. Why does a zero learning rate leave the model unchanged?
3. The exact-data test reaches a loss below `1e-8` but the noisy-data
   test settles near `3e-3`. What is the floor in the noisy case, and why
   can it not be reached?
4. Why is the mean divided by `n` inside the graph, rather than only in
   `LinearModel::loss`?
5. If you doubled the learning rate, would the model converge faster?
   Always?
