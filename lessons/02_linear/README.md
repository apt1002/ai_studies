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

## The exercise, and its answer

The exercise was to implement `LinearModel::forward` in
`crates/linear/src/model.rs`: build the graph and return a `Forward`
naming the weight leaf, the bias leaf, and the loss node. The worked
solution is now in place. Read it alongside the hints below.

```console
cargo test -p linear
cargo run -p linear --example fit_a_line
```

The second command prints the loss as it falls. On noisy data it settles
near `0.003` with `weight = 3.020` and `bias = 1.992`, against true values
of `3` and `2`. The gap is the noise, not a bug.

## Notes on the solution

- Create the parameter leaves once, outside the loop over samples. Every
  sample must use the same nodes, or the loss will not be the mean square
  of the same model for every sample.
- Start the sum at zero. One clean way to build a sum over a variable
  number of samples is to begin with `let mut total = graph.leaf(0.0);`
  and then `total = graph.add(total, term)` inside the loop. Each step
  creates a new node, and the final `total` is the sum.
- Divide by `n` at the end to get the mean. The solution multiplies by a
  leaf holding `1.0 / n`, which is one node cheaper than dividing by
  `n` and numerically identical here.
- An independent `f64` mean-squared-error already exists as
  `LinearModel::loss`. The graph must agree with it. That is why one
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

Second, centring the data matters. With `x` spread symmetrically around
zero, the two parameters are independent and each converges at its own
rate. With `x` in `[0, 1]`, weight and bias are correlated: changing one
can partly cancel the other. Descent then has to move them together, so
both converge more slowly. After 150 steps on exact data, `[-1, 1)` has
reached zero loss while `[0, 1)` is still at `0.0036`. This is the
conditioning of the problem, and it is the same phenomenon that makes
feature normalisation important for real models.

## Why this is not yet a neural network

It is a neural network with one linear unit and no hidden layer. The step
from here to a multilayer perceptron is a hidden layer with a non-linear
activation, and the chain rule doing exactly what it does now, one layer
deeper.

## An edge case worth seeing

With a single sample at `x = 0`, the weight has no effect on the loss, so
its gradient is exactly zero while the bias gradient is not. That is
identifiability showing up as arithmetic: one point cannot pin down a
slope. `a_lone_sample_at_zero_cannot_determine_the_weight` records it.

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
