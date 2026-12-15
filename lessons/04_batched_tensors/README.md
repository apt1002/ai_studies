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

In the last example, the left has two `4 x 6` matrices (batch shape
`[2, 1]`) and the right has three `6 x 5` matrices (batch shape
`[1, 3]`). Broadcasting gives batch shape `[2, 3]`, so there are six
`4 x 5` output matrices. Each left matrix is used three times, and each
right matrix is used twice. Sharing a `[3, 4]` weight across a batch is
the middle example: one weight is reused for every batch item.

The leading batch dimensions are not limited to one. In transformer
attention, `Q` and `K` often have shape `[batch, heads, seq, d]`. One
batch axis separates independent sequences and another separates
attention heads. Multiplying `Q` by `K` transposed over its last two
axes produces `[batch, heads, seq, seq]`: a separate score matrix for
every `(batch, head)` pair. A padding mask `[batch, 1, 1, seq]` can
then broadcast across heads and query positions without copying the
mask for every head, while a per-head bias `[1, heads, seq, seq]` can
broadcast across batches. Keeping the axes separate preserves those
independent broadcasts and the output shape. Internally, `matmul` can
flatten the leading shape into the one `b` loop index and still restore
all leading axes afterward.

For each output batch number `b`, row `i`, and column `j`:

```text
output[b, i, j] = sum over k of left[left_batch, i, k]
                                  * right[right_batch, k, j]
```

Here `b` is a flat index into the broadcast batch shape. `left_batch`
and `right_batch` are the corresponding batch numbers in the two
operands, found with `broadcast_index`:

```text
left_batch  = broadcast_index(b, batch_shape, left_batch_shape)
right_batch = broadcast_index(b, batch_shape, right_batch_shape)
```

If an operand has no batch dimensions, as the `[3, 4]` weight does in
the middle example, its `broadcast_index` result is always 0.

You cannot pass `b` directly to both operands. `b` indexes the broadcast
batch shape, while each operand has its own batch layout. For batch
shapes `[2, 1]` and `[1, 3]`, `b = 3` means output coordinate
`(1, 0)`. The left operand has only two matrices, so `b = 3` is out of
bounds there, and the right operand must use its batch 0. The two
mappings return 1 for the left and 0 for the right. Only when both
operands have the same batch shape do both mappings coincide with `b`.

With those batch numbers chosen, `left[left_batch]` is an
`m x inner` matrix and `right[right_batch]` is an `inner x n` matrix.
Entry `j` of output row `i` is the dot product of row `i` from the left
matrix with column `j` from the right matrix. Index `k` moves along
that shared inner dimension, visiting the left row and right column in
step and summing their products:

```text
output[b, i, j] = left[left_batch, i, 0] * right[right_batch, 0, j]
                + left[left_batch, i, 1] * right[right_batch, 1, j]
                + ...
                + left[left_batch, i, inner - 1]
                  * right[right_batch, inner - 1, j]
```

Each row `i` is computed independently. For fixed `b` and `i`,
`left[left_batch, i, :]` multiplies the same right matrix to produce
output row `i`, so you could view `i` as batching a stack of
vector-matrix products. In attention, each query position is processed
this way. Likewise, each column `j` could be viewed as one
matrix-vector product. But in the shape rules, `i` and `j` are the two
matrix axes: `i` is always the left row axis, and `j` is always the
right column axis. Only `b` ranges over the leading batch dimensions and
broadcasts between operands.

Why keep both `b` and `i`? The row view works only while one pair of
matrices is fixed. When both operands have non-singleton batch
dimensions, each `b` selects a different pair: batch 0 multiplies
`left_0` by `right_0`, batch 1 multiplies `left_1` by `right_1`, and so
on. A row number alone cannot say which right matrix to use. If the
right operand has no batch dimensions, as with a shared weight,
flattening batch and rows into one axis gives the same numbers, but the
general operation must also pair per-batch right operands and preserve
the broadcast batch shape.

For the `[2, 1, 4, 6] @ [1, 3, 6, 5]` example, the six output batch
numbers map as follows:

```text
b  batch coordinate  left_batch  right_batch
0  (0, 0)            0           0
1  (0, 1)            0           1
2  (0, 2)            0           2
3  (1, 0)            1           0
4  (1, 1)            1           1
5  (1, 2)            1           2
```

Each batch item of a tensor is a contiguous block of `rows * columns`
elements. Once `left_batch` and `right_batch` are known, they give the
starting offset of the two matrices: the batch number multiplied by the
block size.

## The exercise and its answer

The exercise was to implement `broadcast_index` and `Tensor::matmul`
in `crates/tensor/src/lib.rs`. The worked solution is now in place.

- `broadcast_index` walks the target shape from the right, extracting
  each target coordinate while dividing the flat index down. It ignores
  source axes of size 1 and any missing leading axes, then rebuilds the
  matching source flat index without materializing a broadcast tensor.
- `matmul` splits each operand's shape into its batch shape and its two
  matrix dimensions, checks rank and inner dimensions, and broadcasts
  the batch shapes with `broadcast_shape`. For each output batch index
  it uses `broadcast_index` to find the left and right matrix blocks,
  then accumulates the inner products in row-major order. The result
  shape is the broadcast batch shape followed by the output rows and
  columns.

Run the tests with:

```console
cargo test -p tensor
```

All tests pass. They cover flat layout, broadcasting, rectangular
products, batch broadcasting, shared rank-2 weights, and rejected
shapes.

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

The solution keeps the last two axes as matrix rows and columns and
broadcasts every earlier axis. That lets one call serve both a shared
weight and a batch of different right-hand matrices, such as attention
keys and values.
