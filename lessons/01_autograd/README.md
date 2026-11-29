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

The crate `crates/micrograd` contains a small arena-based graph:

- `Graph::leaf(x)` creates an input or parameter.
- `Graph::add`, `sub`, `mul`, ... create computed values.
- `Graph::value(id)` reads a value.
- `Graph::grad(id)` reads its gradient after a backward pass.
- `Graph::backward(loss)` walks the graph in reverse.

A `ValueId` is an index into a vector of nodes. This avoids reference
counting and interior mutability, and it makes the borrow checker happy.
Because a node can only refer to values that already exist, insertion
order is a topological order. That is why `backward` can simply walk the
vector backwards.

Addition is already implemented as a worked example. The other operations
contain `todo!()`.

## Your first task

Implement **subtraction** and **multiplication** in
`Graph::local_backward`. Then run:

```console
cargo test -p micrograd
```

You will still fail tests for the operations you have not reached yet.
That is expected. Look for `subtraction_gradient` and
`multiplication_gradient` to pass.

Hints:

- For `Sub(a, b)`, changing `a` by one changes `a - b` by one. Changing
  `b` by one changes it by minus one.
- For `Mul(a, b)`, the local derivative with respect to `a` is `b`, and
  with respect to `b` is `a`.
- The variable `g` in `local_backward` is already `dL/d(node)`. Multiply
  each local derivative by `g` before returning it.
- Read the current values with `self.value(a)`, not from the op fields.

## The full derivative table

Work through the remaining arms in any order. The tests check each one.

| Operation        | Local derivative                          |
| ---------------- | ----------------------------------------- |
| `a + b`          | `1` and `1`                               |
| `a - b`          | `1` and `-1`                              |
| `a * b`          | `b` and `a`                               |
| `a / b`          | `1/b` and `-a/b^2`                        |
| `a^n`            | `n * a^(n-1)`                             |
| `-a`             | `-1`                                      |
| `exp(a)`         | `exp(a)`                                  |
| `log(a)`         | `1/a`                                     |
| `tanh(a)`        | `1 - tanh(a)^2`                           |
| `relu(a)`        | `1` if `a > 0`, otherwise `0`             |

Two of these reuse the node's own output: `exp` and `tanh`. The stored
`Node::data` is that output, so you do not need to recompute it.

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
2. Why does `backward` start with gradient 1?
3. What would go wrong if we called `local_backward` in insertion order
   instead of reverse insertion order?
4. Why is the derivative of `relu` at exactly zero ambiguous, and why does
   it not matter in practice?
