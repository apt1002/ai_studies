# Lesson 3: A network with a hidden layer

The linear model in Lesson 2 can only predict a straight line. We now add
two hidden neurons and a `tanh` activation, which lets the prediction bend.
The scalar autograd engine still does all the differentiation.

For input `x`, the model computes:

```text
h0 = tanh(input_weights[0] * x + hidden_biases[0])
h1 = tanh(input_weights[1] * x + hidden_biases[1])
prediction = output_weights[0] * h0
           + output_weights[1] * h1
           + output_bias
```

The training target is the mean squared error across the samples. The
test data follows `y = x²` at five points. A straight line cannot fit
all five, so it gives the hidden layer something useful to learn.

## The exercise and its answer

The exercise was to implement `Mlp::forward` in `crates/mlp/src/lib.rs`.
The worked solution builds the prediction and mean squared error as a
`Graph`, then returns a `Forward` holding the seven parameter leaves and
the loss node. The parameter order is two input weights, two hidden
biases, two output weights, then the output bias.

The solution creates the parameter leaves **once**, before visiting the
samples, and reuses them for every sample. Each sample has its own input
and target leaves. It starts the total squared error at zero, adds each
sample's squared error, then divides by the number of samples.
`Mlp::predict` and `Mlp::loss` show the same calculation with plain
`f64` values. `Mlp::step` shows how the graph and its parameter gradients
are used to update the model.

Run the exercise tests with:

```console
cargo test -p mlp
```

All tests pass. `every_parameter_gradient_matches_finite_differences`
checks the gradient of each of the seven parameters independently.

## Think before coding

1. Why would using the same input weight for both hidden neurons restrict
   what the model can learn?
2. Where does the nonlinearity enter? What happens if you remove `tanh`?
3. Why must the parameter leaves be shared across the five samples?

Notice that every sample adds to the gradients of the same seven leaves.
That is how one update uses information from the whole dataset.
