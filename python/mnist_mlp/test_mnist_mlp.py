import pytest
import torch
from mnist_mlp import MnistMlp, evaluate, load_datasets, load_loaders, train_epoch
from torch import nn


@pytest.fixture(scope="module")
def datasets():
    return load_datasets()


def test_mnist_dataset_has_expected_format(datasets):
    train, test = datasets
    assert len(train) == 60_000
    assert len(test) == 10_000
    image, label = train[0]
    assert image.shape == (1, 28, 28)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()
    assert 0 <= label < 10


def test_model_has_one_hidden_layer_and_ten_logits():
    torch.manual_seed(0)
    model = MnistMlp(hidden_size=32)
    logits = model(torch.randn(4, 1, 28, 28))
    assert logits.shape == (4, 10)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == (28 * 28 + 1) * 32 + (32 + 1) * 10


def test_train_epoch_updates_parameters():
    torch.manual_seed(0)
    train_loader, _ = load_loaders(train_samples=128, test_samples=64, batch_size=32, seed=0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    loss = train_epoch(model, train_loader, optimizer)

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))
    assert loss >= 0.0
    assert model.training
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters(), strict=True)
    )


class ProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.training_states: list[bool] = []
        self.grad_states: list[bool] = []

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.training_states.append(self.training)
        self.grad_states.append(torch.is_grad_enabled())
        return torch.zeros(images.size(0), 10, device=images.device)


def test_evaluate_uses_eval_and_no_grad():
    _, test_loader = load_loaders(train_samples=64, test_samples=64, batch_size=32, seed=0)
    model = ProbeModel()
    expected = sum((labels == 0).sum().item() for _, labels in test_loader) / 64

    accuracy = evaluate(model, test_loader)

    assert accuracy == pytest.approx(expected)
    assert model.training_states
    assert not any(model.training_states)
    assert model.grad_states
    assert not any(model.grad_states)


def test_mlp_learns_mnist():
    torch.manual_seed(0)
    train_loader, test_loader = load_loaders(
        train_samples=4096,
        test_samples=1024,
        batch_size=64,
        seed=0,
    )
    model = MnistMlp(hidden_size=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    losses = [train_epoch(model, train_loader, optimizer) for _ in range(3)]
    accuracy = evaluate(model, test_loader)

    assert losses[-1] < losses[0]
    assert accuracy > 0.88
