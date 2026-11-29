# Lesson 1: Reverse-mode autograd from scratch

Neural networks learn by gradient descent. To do that, we need the gradient
of a loss with respect to every parameter. Reverse-mode automatic
differentiation computes all of those gradients in one backward pass.

We will build it for scalars first. The mathematics is the same for whole
matrices; only the data structures and the local derivatives get bigger.

## The one idea

If `L` depends on `y`, and `y` depends on `x`, the chain rule says:

```text
dL/dx = dL/dy * dy/dx
```

The first factor is the **upstream gradient**. The second is the **local
derivative** of the operation that produced `y`. Backpropagation starts at
the loss with upstream gradient 1, and applies this rule to every node in
reverse order.

If a value is used more than once, its contributions are **added**. For
example, if `y = x*x + x`, then

```text
dy/dx = (x + x) + 1 = 2x + 1
```

## What is already here

The crate `crates/micrograd` has three pieces:

- `Graph` is an append-only arena of nodes. `Graph::leaf(x)` creates an
  input or parameter; `Graph::add`, `sub`, `mul`, ... create computed
  values; `Graph::value(id)` reads a value.
- `Op` is the operation that produced a node. `Op::forward` computes the
  value from its inputs. `Op::backward` pushes the output gradient back to
  its inputs.
- `Gradient<'a>` holds the derivative of one output with respect to every
  node. `Gradient::new(&graph, loss)` runs the backward pass, and
  `gradient.grad(id)` reads a derivative.

A `ValueId` is an index into the node vector. This avoids reference
counting and interior mutability. Because a node can only refer to values
that already exist, insertion order is a topological order, and reverse
insertion order is valid for backpropagation.

`Gradient` borrows the graph immutably and owns its own vector of
derivatives. That has two consequences. The graph stays unchanged, and you
can compute several independent gradients from one graph, for example one
per loss.

`Op::forward` and the derivative rules for `Add`, `Sub`, and `Mul` are
worked examples. The other rules contain `todo!()`.

## Your task

Implement the remaining arms of `Op::backward`:

```text
Div, Pow, Neg, Exp, Log, Tanh, Relu
```

Use `Add`, `Sub`, and `Mul` as models. The signature is:

```rust
fn backward(
    &self,
    output: f64,
    output_gradient: f64,
    read: impl Fn(ValueId) -> f64,
    mut accumulate: impl FnMut(ValueId, f64),
)
```

- `output_gradient` is `dL/d(this node)`, the gradient arriving from
  downstream.
- `read(parent)` returns the current value of an input.
- `accumulate(parent, contribution)` adds a derivative to that input.
  Add rather than assign, because a value may feed several paths.
- `output` is this node's own value. `Exp` and `Tanh` need it, and it
  saves recomputing.

Then run:

```console
cargo test -p micrograd
```

Seven tests currently fail. That is expected; each one names the rule it
needs. Use a filtered run when the output is noisy:

```console
cargo test -p micrograd division_gradient
```

## The full derivative table

The table shows what to add to each input's gradient, where `g` is
`output_gradient` and `read` returns an input's value.

| Operation | First input         | Second input          |
| --------- | ------------------- | --------------------- |
| `a + b`   | `g`                 | `g`                   |
| `a - b`   | `g`                 | `-g`                  |
| `a * b`   | `read(b) * g`       | `read(a) * g`         |
| `a / b`   | `g / read(b)`       | `-read(a) * g / b^2`  |
| `a ^ n`   | `n * read(a)^(n-1) * g` |                   |
| `-a`      | `-g`                |                       |
| `exp(a)`  | `output * g`        |                       |
| `log(a)`  | `g / read(a)`       |                       |
| `tanh(a)` | `(1 - output^2) * g` |                      |
| `relu(a)` | `g` if `read(a) > 0`, else `0` |             |

`Exp`, `Tanh`, and `Relu` can reuse `output`, because `output > 0` and
`read(a) > 0` agree. The table uses `read` for `Relu` only because it is
more obvious.

## Checking your work

The test suite contains literal checks and central finite-difference
checks. A finite difference estimates a derivative by nudging the input:

```text
f'(x) ~= (f(x + h) - f(x - h)) / (2h)
```

It is slow and approximate, so we use it only as an oracle in tests, never
for training.

## When the tests pass

You will have a working autograd engine. Then we can use it to train a
linear model and a small multilayer perceptron, and see the same ideas at
work in a language model.

## Questions to answer yourself

1. Why must the gradient of a value used twice be added, not replaced?
2. Why does `Gradient::new` start with gradient 1?
3. What would go wrong if `Gradient::new` visited nodes in insertion order
   instead of reverse insertion order?
4. Why is the derivative of `relu` at exactly zero ambiguous, and why does
   it not matter in practice?
5. Why does `Gradient` own its own vector instead of writing into the
   nodes?
