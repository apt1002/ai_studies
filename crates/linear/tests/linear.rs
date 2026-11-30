use linear::{descend, line, Dataset, LinearModel, Sample, TrainConfig};

fn assert_close(actual: f64, expected: f64) {
    let tolerance = 1e-6 * expected.abs().max(1.0);
    assert!((actual - expected).abs() < tolerance, "actual {actual}, expected {expected}");
}

#[test]
fn dataset_is_deterministic_for_a_seed() {
    let first = line(20, 3.0, 2.0, 0.0, 7);
    let second = line(20, 3.0, 2.0, 0.0, 7);
    assert_eq!(first, second);
    assert_eq!(first.len(), 20);

    let other = line(20, 3.0, 2.0, 0.0, 8);
    assert_ne!(first, other);
}

#[test]
fn dataset_without_noise_lies_exactly_on_the_line() {
    let dataset = line(50, 3.0, 2.0, 0.0, 7);
    for Sample { x, y } in dataset.samples() {
        assert_close(*y, 3.0 * x + 2.0);
        assert!((-1.0..1.0).contains(x), "x out of range: {x}");
    }
}

#[test]
fn prediction_and_loss_agree_with_the_definition() {
    let model = LinearModel::new(3.0, 2.0);
    assert_eq!(model.predict(0.5), 3.5);

    let dataset = Dataset::new(vec![
        Sample { x: 0.0, y: 2.0 },
        Sample { x: 1.0, y: 5.0 },
    ]);
    assert_eq!(model.loss(&dataset), 0.0);

    let model = LinearModel::zero();
    // Predictions are 0. Errors are -2 and -5. Mean square is
    // (4 + 25) / 2 = 14.5.
    assert_eq!(model.loss(&dataset), 14.5);
}

#[test]
fn a_perfect_model_has_zero_gradient() {
    let dataset = line(30, 3.0, 2.0, 0.0, 11);
    let model = LinearModel::new(3.0, 2.0);
    let mut graph = micrograd::Graph::new();
    let forward = model.forward(&mut graph, &dataset);
    let gradient = micrograd::Gradient::new(&graph, forward.loss);
    assert_close(gradient.grad(forward.weight), 0.0);
    assert_close(gradient.grad(forward.bias), 0.0);
}

#[test]
fn loss_gradient_matches_finite_differences() {
    let dataset = line(15, -1.5, 0.75, 0.2, 3);
    let model = LinearModel::new(0.4, -0.3);
    let mut graph = micrograd::Graph::new();
    let forward = model.forward(&mut graph, &dataset);
    let gradient = micrograd::Gradient::new(&graph, forward.loss);

    let h = 1e-6;
    let weight_numeric = {
        let plus = LinearModel::new(model.weight() + h, model.bias());
        let minus = LinearModel::new(model.weight() - h, model.bias());
        (plus.loss(&dataset) - minus.loss(&dataset)) / (2.0 * h)
    };
    let bias_numeric = {
        let plus = LinearModel::new(model.weight(), model.bias() + h);
        let minus = LinearModel::new(model.weight(), model.bias() - h);
        (plus.loss(&dataset) - minus.loss(&dataset)) / (2.0 * h)
    };
    assert_close(gradient.grad(forward.weight), weight_numeric);
    assert_close(gradient.grad(forward.bias), bias_numeric);
}

#[test]
fn one_step_descends() {
    let dataset = line(20, 3.0, 2.0, 0.0, 5);
    let start = LinearModel::zero();
    let (_, history) = descend(start, &dataset, TrainConfig::new(0.1, 1));
    assert!(history.final_loss() < history.first_loss(), "loss did not decrease");
}

#[test]
fn exact_data_converges_to_the_true_parameters() {
    let dataset = line(50, 3.0, 2.0, 0.0, 7);
    let (model, history) = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.1, 300));
    assert_close(model.weight(), 3.0);
    assert_close(model.bias(), 2.0);
    assert!(history.final_loss() < 1e-8, "final loss {}", history.final_loss());
}

#[test]
fn noisy_data_converges_to_the_best_fit_line() {
    let dataset = line(50, 3.0, 2.0, 0.1, 7);
    let (model, history) = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.1, 300));
    assert!((model.weight() - 3.0).abs() < 0.2, "weight {}", model.weight());
    assert!((model.bias() - 2.0).abs() < 0.2, "bias {}", model.bias());
    assert!(history.final_loss() < history.first_loss());
}

#[test]
fn history_records_every_step_including_the_start() {
    let dataset = line(10, 3.0, 2.0, 0.0, 1);
    let (_, history) = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.1, 25));
    assert_eq!(history.len(), 26);
    assert_eq!(history.losses()[0], LinearModel::zero().loss(&dataset));
}

#[test]
fn learning_rate_of_zero_changes_nothing() {
    let dataset = line(10, 3.0, 2.0, 0.0, 1);
    let (model, history) = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.0, 10));
    assert_eq!(model, LinearModel::zero());
    assert!(history.losses().iter().all(|&loss| loss == history.first_loss()));
}

#[test]
#[should_panic(expected = "non-finite")]
fn divergence_is_reported_instead_of_poisoning_the_model() {
    let dataset = line(50, 3.0, 2.0, 0.0, 7);
    let _ = descend(LinearModel::zero(), &dataset, TrainConfig::new(3.0, 400));
}

#[test]
#[should_panic(expected = "empty dataset")]
fn empty_dataset_is_rejected() {
    let dataset = Dataset::new(Vec::new());
    let _ = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.1, 10));
}

#[test]
fn a_lone_sample_at_zero_cannot_determine_the_weight() {
    // With one point and x = 0, the weight has no effect on the loss, so
    // its gradient is zero. The bias does affect the loss, so it moves.
    let dataset = Dataset::new(vec![Sample { x: 0.0, y: 3.0 }]);
    let model = LinearModel::new(5.0, 0.0);
    let mut graph = micrograd::Graph::new();
    let forward = model.forward(&mut graph, &dataset);
    let gradient = micrograd::Gradient::new(&graph, forward.loss);
    assert_eq!(gradient.grad(forward.weight), 0.0);
    assert_eq!(gradient.grad(forward.bias), -6.0);
}
