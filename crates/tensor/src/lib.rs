//! Dense `f64` tensors with broadcasting and batched matrix multiplication.
//!
//! See `lessons/04_batched_tensors/README.md` for the guided exercise.

/// A dense, row-major `f64` tensor.
///
/// Elements are stored contiguously, with the last dimension varying
/// fastest. For shape `[2, 3]`, element `(row, column)` is at flat index
/// `row * 3 + column`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Tensor {
    /// Creates a tensor from a shape and its row-major data.
    ///
    /// # Panics
    ///
    /// Panics if `data.len()` does not equal the product of `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            element_count(&shape),
            "data length {} does not match shape {:?}",
            data.len(),
            shape,
        );
        Self { shape, data }
    }

    pub fn shape(&self) -> &[usize] { &self.shape }

    pub fn data(&self) -> &[f64] { &self.data }

    pub fn rank(&self) -> usize { self.shape.len() }

    pub fn len(&self) -> usize { self.data.len() }

    pub fn is_empty(&self) -> bool { self.data.is_empty() }

    /// Reads one element by its full set of row-major indices.
    ///
    /// # Panics
    ///
    /// Panics if the index has the wrong rank or is out of bounds.
    pub fn get(&self, indices: &[usize]) -> f64 {
        assert_eq!(indices.len(), self.shape.len(), "index has the wrong rank");
        assert!(
            indices.iter().zip(&self.shape).all(|(&index, &dim)| index < dim),
            "index {indices:?} is out of bounds for shape {:?}",
            self.shape,
        );
        let offset: usize = indices
            .iter()
            .zip(strides(&self.shape))
            .map(|(&index, stride)| index * stride)
            .sum();
        self.data[offset]
    }

    /// Repeats this tensor across new or singleton dimensions.
    ///
    /// Shapes align from the right. Missing leading dimensions count as
    /// 1, and a dimension of size 1 can repeat to any target size. For
    /// example, shape `[2, 1]` broadcasts to `[2, 3]` by repeating each
    /// row across three columns.
    ///
    /// # Panics
    ///
    /// Panics if this tensor cannot be broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        let compatible = broadcast_shape(&self.shape, shape);
        assert!(
            compatible.as_slice() == shape,
            "cannot broadcast shape {:?} to {shape:?}",
            self.shape,
        );
        let data = (0..element_count(shape))
            .map(|flat| self.data[broadcast_index(flat, shape, &self.shape)])
            .collect();
        Tensor::new(shape.to_vec(), data)
    }

    /// Adds two tensors, broadcasting both to a common shape.
    ///
    /// # Panics
    ///
    /// Panics if the shapes cannot be broadcast together.
    pub fn add(&self, other: &Tensor) -> Tensor {
        let shape = broadcast_shape(&self.shape, &other.shape);
        let left = self.broadcast_to(&shape);
        let right = other.broadcast_to(&shape);
        let data = left
            .data
            .iter()
            .zip(&right.data)
            .map(|(left_value, right_value)| left_value + right_value)
            .collect();
        Tensor::new(shape, data)
    }

    /// Multiplies two tensors with batched matrix multiplication.
    ///
    /// Both operands must have rank at least 2. Their last two dimensions
    /// form a matrix; all earlier dimensions are batch dimensions. Batch
    /// shapes broadcast together, and the last dimension of `self` must
    /// equal the second-to-last dimension of `other`. The result shape is
    /// the broadcast batch shape followed by the left row count and the
    /// right column count.
    ///
    /// # Panics
    ///
    /// Panics if either tensor has rank below 2, the inner dimensions do
    /// not match, or the batch shapes cannot be broadcast together.
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (left_batch_shape, left_rows, left_inner) = split_matrix_shape(&self.shape);
        let (right_batch_shape, right_inner, right_columns) = split_matrix_shape(&other.shape);
        assert_eq!(left_inner, right_inner, "matmul inner dimensions differ");
        let mut output_shape = broadcast_shape(left_batch_shape, right_batch_shape);
        let batch_count = element_count(&output_shape);
        let mut data = Vec::with_capacity(batch_count * left_rows * right_columns);
        for batch_index in 0..batch_count {
            let left_batch = broadcast_index(batch_index, &output_shape, left_batch_shape);
            let right_batch = broadcast_index(batch_index, &output_shape, right_batch_shape);
            for row in 0..left_rows {
                for column in 0..right_columns {
                    let mut sum = 0.0;
                    for inner in 0..left_inner {
                        let left_offset = inner + left_inner * (row + left_rows * left_batch);
                        let right_offset = column + right_columns * (inner + right_inner * right_batch);
                        sum += self.data[left_offset] * other.data[right_offset];
                    }
                    data.push(sum);
                }
            }
        }
        output_shape.push(left_rows);
        output_shape.push(right_columns);
        Tensor::new(output_shape, data)
    }
}

/// Splits a shape into its broadcast batch shape, row count, and column
/// count.
fn split_matrix_shape(shape: &[usize]) -> (&[usize], usize, usize) {
    let rank = shape.len();
    assert!(rank >= 2, "matmul requires rank at least 2");
    (&shape[..rank - 2], shape[rank - 2], shape[rank - 1])
}

fn element_count(shape: &[usize]) -> usize { shape.iter().product() }

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Vec<usize> {
    let rank = lhs.len().max(rhs.len());
    let lhs_padding = rank - lhs.len();
    let rhs_padding = rank - rhs.len();
    let mut shape = Vec::with_capacity(rank);
    for axis in 0..rank {
        let left = if axis < lhs_padding { 1 } else { lhs[axis - lhs_padding] };
        let right = if axis < rhs_padding { 1 } else { rhs[axis - rhs_padding] };
        let size = if left == right {
            left
        } else if left == 1 {
            right
        } else if right == 1 {
            left
        } else {
            panic!("cannot broadcast shapes {lhs:?} and {rhs:?}");
        };
        shape.push(size);
    }
    shape
}

/// Maps a flat index in `target_shape` to the corresponding flat index in
/// `source_shape`.
///
/// `source_shape` broadcasts to `target_shape`. Shapes align from the
/// right, missing leading axes contribute 0, and an axis of size 1 in
/// `source_shape` contributes 0 regardless of its target coordinate.
fn broadcast_index(target_flat: usize, target_shape: &[usize], source_shape: &[usize]) -> usize {
    let padding = target_shape.len() - source_shape.len();
    let mut remaining = target_flat;
    let mut source_flat = 0;
    let mut source_stride = 1;
    for source_axis in (0..source_shape.len()).rev() {
        let target_size = target_shape[padding + source_axis];
        let source_size = source_shape[source_axis];
        if source_size != 1 {
            assert_eq!(source_size, target_size, "source sizes above 1 must equal target sizes");
            source_flat += source_stride * (remaining % target_size);
            source_stride *= target_size;
        }
        remaining /= target_size;
    }
    source_flat
}
