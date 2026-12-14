# Lesson 4: Batched tensors and matrix multiplication

Lessons 2 and 3 processed one sample at a time. A language model handles
many tokens in several sequences at once. Packing those numbers into a
dense tensor lets one matrix multiply update a whole batch.

This lesson builds tensor storage, broadcasting, and batched matrix
multiplication as plain `f64` values. Gradients stay scalar for now; the
new ideas are shapes and indexing.

## Shapes and row-major layout

A `Tensor` has a shape and a flat vector of `f64` values. The shape is a
list of dimension sizes, and its length is the rank. The empty shape
`[]` is a scalar with one element.

Elements are stored in row-major order, with the last dimension varying
fastest. For shape `[2, 3]`:

```text
shape [2, 3]
data  [1, 2, 3, 4, 5, 6]
rows  [1, 2, 3] and [4, 5, 6]
```

The strides for shape `[2, 3]` are `[3, 1]`, so element `(row, column)`
is at flat index `row * 3 + column`. For shape `[2, 2, 3]`, the strides
are `[6, 3, 1]`. `Tensor::new` checks that the data length equals the
product of the shape, and `Tensor::get` turns a full index into a flat
offset using the provided `strides` helper.

## Broadcasting

Broadcasting lines shapes up from the right. Missing leading dimensions
count as 1, and a dimension of size 1 can repeat to any size. Any other
pair of dimensions must be equal. For example:

```text
[2, 1] with [1, 3] -> [2, 3]
[2, 1] with [3]    -> [2, 3]
[2, 3] with [4, 3] -> error
```

`broadcast_shape` implements this size rule. `broadcast_to` repeats a
tensor's data to a requested shape, and `add` broadcasts both operands
and sums them elementwise. Both are already written in terms of
`broadcast_index`, which is your job.

For each flat index in the target tensor, `broadcast_index` must find
the matching flat index in the source tensor. One way to do that is to
turn the target flat index into one coordinate per target axis using
the target strides. A source axis of size 1 ignores its coordinate, and
missing source axes are dropped. The remaining coordinates are
recombined with the source strides.

## Batched matrix multiplication

`Tensor::matmul` uses the last two dimensions of each operand as a
matrix. All earlier dimensions are batch dimensions. Batch shapes
broadcast together with the same rule as above, and the inner matrix
dimensions must match:

```text
left.shape[rank - 1] == right.shape[rank - 2]
```

The result shape is the broadcast batch shape followed by the left row
count and the right column count. Some examples:

```text
[2, 3] @ [3, 4]               -> [2, 4]
[5, 2, 3] @ [3, 4]            -> [5, 2, 4]
[2, 1, 4, 6] @ [1, 3, 6, 5]   -> [2, 3, 4, 5]
```

In the last example, four matrices from the left meet six matrices from
the right, producing twelve matrices. Sharing a `[3, 4]` weight across
a batch is the middle example: one weight is reused for every batch
item.

For each batch number `b` and matrix indices `i` and `j`:

```text
output[b, i, j] = sum over k of left[left_batch, i, k]
                                  * right[right_batch, k, j]
```

Each batch item of a tensor is a contiguous block of `rows * columns`
elements. `broadcast_index` maps the output batch number to the batch
number of each operand, giving the starting offset of the two matrices.

## Your exercise

Implement `broadcast_index` and `Tensor::matmul` in
`crates/tensor/src/lib.rs`.

- `broadcast_index` maps a flat target index to the matching flat
  source index. The provided `strides` helper is useful here. Source
  axes of size 1 and missing leading axes both contribute 0.
- `matmul` checks the panics documented on the method, finds the
  broadcast batch shape with `broadcast_shape`, loops over the output
  batch and matrix entries, and returns a new `Tensor` with the batch
  shape followed by the output rows and columns.

Run the exercise tests with:

```console
cargo test -p tensor
```

The layout tests and the two broadcast rejection tests pass immediately.
The broadcasting value tests and every matrix multiplication test fail at
`todo!()` until you complete the two functions.

## Think before coding

1. Why does the last dimension have stride 1, while the first dimension
   has the largest stride?
2. Why can `[2, 1]` and `[1, 3]` broadcast to `[2, 3]`, but `[2]` and
   `[3]` cannot broadcast together?
3. In `[2, 1, 4, 6] @ [1, 3, 6, 5]`, how many times is each `4 x 6`
   matrix used?
4. Why must the inner dimensions match instead of broadcasting?
5. For a batch item stored contiguously, why is its flat starting offset
   the batch number multiplied by `rows * columns`?

After the tests pass, tell me what you noticed, or show me a failing
test. I will review the implementation and help with the next step.
