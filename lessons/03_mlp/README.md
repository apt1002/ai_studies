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

## Your exercise

Implement `Mlp::forward` in `crates/mlp/src/lib.rs`. It should build the
prediction and mean squared error as a `Graph`, then return a `Forward`
holding the seven parameter leaves and the loss node. The parameter order
is two input weights, two hidden biases, two output weights, then the
output bias.

Create the parameter leaves **once**, before visiting the samples. Reuse
them for every sample. Each sample has its own input and target leaves.
Start the total squared error at zero, add each sample's squared error,
then divide by the number of samples. `Mlp::predict` and `Mlp::loss` show
the same calculation with plain `f64` values. `Mlp::step` shows how the
graph and its parameter gradients are used to update the model.

Run the exercise tests with:

```console
cargo test -p mlp
```

The graph and training tests will fail at `todo!()` until you complete
`forward`. `every_parameter_gradient_matches_finite_differences` checks
the gradient of each of the seven parameters independently.

## Think before coding

1. Why would using the same input weight for both hidden neurons restrict
   what the model can learn?
2. Where does the nonlinearity enter? What happens if you remove `tanh`?
3. Why must the parameter leaves be shared across the five samples?

After the tests pass, tell me what you noticed, or show me a failing test.
I will review the implementation and help with the next step.
