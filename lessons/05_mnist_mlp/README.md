# Lesson 5: MNIST digit classification with PyTorch

Lesson 3 built a small multilayer perceptron by hand. The ideas do not
change here: a hidden layer with a nonlinearity, a loss, gradients, and
gradient descent. What changes is the toolchain. This lesson is mostly
about becoming fluent with PyTorch's standard building blocks.

We train a small MLP to classify 28 x 28 images of handwritten digits
from the MNIST dataset into the ten classes 0 through 9.

The exercise code is in `python/mnist_mlp/`; this guide lives in
`lessons/05_mnist_mlp/`.

## What PyTorch gives us

- `torch.Tensor`: a dense multi-dimensional array with a dtype and a
  device, together with the operations that built it.
- `nn.Module`: the standard base class for a model. It holds layers and
  parameters and defines `forward`.
- `torchvision.datasets` and `transforms`: standard datasets such as
  MNIST, plus input preprocessing.
- `DataLoader`: batches, shuffles, and iterates over a dataset.
- `nn.CrossEntropyLoss` and `torch.optim`: common losses and optimizers.
- `model.train()`, `model.eval()`, and `torch.no_grad()`: explicit
  training and evaluation modes.

The MNIST data is downloaded once into `python/mnist_mlp/data/` by
`torchvision` and is not version-controlled.

## The model

For a batch of images, the model computes:

```text
images  [batch, 1, 28, 28]
flatten [batch, 784]
hidden  [batch, hidden_size]   Linear(784, hidden_size), then ReLU
logits  [batch, 10]            Linear(hidden_size, 10)
```

`CrossEntropyLoss` takes the raw ten logits and applies log-softmax
internally. Do not apply softmax in the model's `forward` method.

## The training and evaluation loop

The supplied `fit` function creates an Adam optimizer and runs
`train_epoch` and `evaluate` for each epoch. The exercise is to make
those two functions work.

Training one batch follows the standard PyTorch rhythm:

```text
set the model to train mode
loop over batches from the loader
predict, compute the loss, call backward(), and step the optimizer
```

Evaluation uses the same forward pass without gradients:

```text
set the model to eval mode
with torch.no_grad():
    predict, take argmax over the ten logits, count correct labels
```

Some details matter:

- Call `optimizer.zero_grad()` before `loss.backward()`, or gradients
  accumulate across batches.
- Return the average loss per sample. Accumulate
  `loss.item() * images.size(0)` and divide by the number of samples.
- Set `model.train()` inside `train_epoch` and `model.eval()` inside
  `evaluate`. The tests check both modes.
- `evaluate` returns accuracy as a fraction in `[0, 1]`.

## The exercise and its answer

The exercise was to implement the classifier, one training epoch, and
evaluation in `python/mnist_mlp/mnist_mlp.py`. The worked solution is now
in place.

- `MnistMlp` creates one hidden `Linear(784, hidden_size)` layer, a ReLU,
  and a `Linear(hidden_size, 10)` output layer. `forward` flattens the
  images and returns raw logits.
- `train_epoch` sets train mode, computes cross-entropy loss, zeroes old
  gradients, backpropagates, steps the optimizer, and returns the
  sample-weighted average loss.
- `evaluate` sets eval mode under `torch.no_grad()`, takes the argmax over
  the logits, and returns a Python `float` accuracy.
- `fit` and `main` remain the supplied scaffolding that connects the data
  loaders, optimizer, training epoch, and evaluation.

Run the tests from the repository root with:

```console
.venv/bin/pytest python/mnist_mlp
```

All tests pass.

You can train and print progress with:

```console
.venv/bin/python python/mnist_mlp/mnist_mlp.py
```

## Think before coding

1. Why does `CrossEntropyLoss` expect raw logits instead of softmax
   output?
2. What happens if you forget `optimizer.zero_grad()`?
3. Why use `model.eval()` and `torch.no_grad()` during evaluation?
4. Why accumulate `loss.item() * images.size(0)` rather than averaging
   each batch's loss equally?
5. What extra work does `DataLoader` do compared with looping directly
   over the dataset?

The key new tools are `loss.backward()` to populate each parameter's
`.grad`, `optimizer.step()` to apply those gradients, and the separate
`model.train()`/`model.eval()` and `torch.no_grad()` controls for
training versus evaluation.
