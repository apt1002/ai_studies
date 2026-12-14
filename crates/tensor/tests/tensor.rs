use tensor::Tensor;

fn tensor(shape: &[usize], data: &[f64]) -> Tensor {
    Tensor::new(shape.to_vec(), data.to_vec())
}

#[test]
fn row_major_indices_read_data_in_order() {
    let values = tensor(
        &[2, 2, 3],
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    );
    assert_eq!(values.rank(), 3);
    assert_eq!(values.len(), 12);
    assert_eq!(values.shape(), &[2, 2, 3]);
    assert_eq!(values.get(&[0, 0, 0]), 0.0);
    assert_eq!(values.get(&[0, 1, 1]), 4.0);
    assert_eq!(values.get(&[1, 0, 2]), 8.0);
    assert_eq!(values.get(&[1, 1, 2]), 11.0);

    let scalar = tensor(&[], &[7.5]);
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.get(&[]), 7.5);
}

#[test]
#[should_panic(expected = "does not match shape")]
fn data_length_must_match_shape() {
    let _ = tensor(&[2, 3], &[0.0; 5]);
}

#[test]
fn broadcast_to_repeats_singleton_and_new_axes() {
    let column = tensor(&[2, 1], &[10.0, 20.0]);
    let grid = column.broadcast_to(&[2, 3]);
    assert_eq!(grid.shape(), &[2, 3]);
    assert_eq!(grid.data(), &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0]);

    let row = tensor(&[3], &[1.0, 2.0, 3.0]);
    let batches = row.broadcast_to(&[2, 2, 3]);
    assert_eq!(batches.shape(), &[2, 2, 3]);
    assert_eq!(
        batches.data(),
        &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
    );

    let scalar = tensor(&[], &[5.0]);
    let filled = scalar.broadcast_to(&[2, 2]);
    assert_eq!(filled.data(), &[5.0, 5.0, 5.0, 5.0]);
}

#[test]
#[should_panic(expected = "cannot broadcast")]
fn broadcast_to_rejects_incompatible_shape() {
    let _ = tensor(&[2, 3], &[0.0; 6]).broadcast_to(&[4, 3]);
}

#[test]
fn add_broadcasts_both_operands() {
    let column = tensor(&[2, 1], &[10.0, 20.0]);
    let row = tensor(&[1, 3], &[1.0, 2.0, 3.0]);
    let sum = column.add(&row);
    assert_eq!(sum.shape(), &[2, 3]);
    assert_eq!(sum.data(), &[11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);

    let scalar = tensor(&[], &[1.5]);
    let matrix = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(scalar.add(&matrix).data(), &[2.5, 3.5, 4.5, 5.5]);
}

#[test]
#[should_panic(expected = "cannot broadcast")]
fn add_rejects_incompatible_shapes() {
    let left = tensor(&[2, 3], &[0.0; 6]);
    let right = tensor(&[2], &[0.0; 2]);
    let _ = left.add(&right);
}

#[test]
fn matmul_multiplies_two_matrices() {
    let left = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let right = tensor(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
    let product = left.matmul(&right);
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(product.data(), &[19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn matmul_multiplies_rectangular_matrices() {
    let left = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let right = tensor(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let product = left.matmul(&right);
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(product.data(), &[58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn matmul_broadcasts_batch_dimensions() {
    let left = tensor(&[2, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    let right = tensor(
        &[1, 3, 2, 2],
        &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0],
    );
    let product = left.matmul(&right);
    assert_eq!(product.shape(), &[2, 3, 2, 2]);
    assert_eq!(
        product.data(),
        &[
            1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            0.0, 2.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ],
    );
}

#[test]
fn rank_two_weight_is_shared_across_leading_batches() {
    let input = tensor(&[2, 1, 2], &[1.0, 2.0, 3.0, 4.0]);
    let weight = tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let bias = tensor(&[2], &[10.0, 20.0]);
    let output = input.matmul(&weight).add(&bias);
    assert_eq!(output.shape(), &[2, 1, 2]);
    assert_eq!(output.data(), &[11.0, 22.0, 13.0, 24.0]);
}

#[test]
#[should_panic(expected = "inner dimensions")]
fn matmul_rejects_mismatched_inner_dimensions() {
    let left = tensor(&[2, 3], &[0.0; 6]);
    let right = tensor(&[2, 2], &[0.0; 4]);
    let _ = left.matmul(&right);
}

#[test]
#[should_panic(expected = "cannot broadcast")]
fn matmul_rejects_incompatible_batch_shapes() {
    let left = tensor(&[2, 2, 2], &[0.0; 8]);
    let right = tensor(&[3, 2, 2], &[0.0; 12]);
    let _ = left.matmul(&right);
}

#[test]
#[should_panic(expected = "rank at least 2")]
fn matmul_requires_rank_at_least_two_on_the_left() {
    let vector = tensor(&[2], &[1.0, 2.0]);
    let matrix = tensor(&[2, 2], &[0.0; 4]);
    let _ = vector.matmul(&matrix);
}

#[test]
#[should_panic(expected = "rank at least 2")]
fn matmul_requires_rank_at_least_two_on_the_right() {
    let matrix = tensor(&[2, 2], &[0.0; 4]);
    let vector = tensor(&[2], &[1.0, 2.0]);
    let _ = matrix.matmul(&vector);
}
