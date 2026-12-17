"""A small PyTorch MLP for MNIST digit classification.

See README.md in this directory for the exercise.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parent / "data"
SEED = 0
TRAIN_SAMPLES = 10_000
TEST_SAMPLES = 2_000
BATCH_SIZE = 128
HIDDEN_SIZE = 128
LEARNING_RATE = 0.003
EPOCHS = 3


def load_datasets(data_dir: Path = DATA_DIR) -> tuple[datasets.MNIST, datasets.MNIST]:
    """Loads the MNIST train and test sets, downloading them if needed."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transform)
    test = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transform)
    return train, test


def load_loaders(
    train_samples: int = TRAIN_SAMPLES,
    test_samples: int = TEST_SAMPLES,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    data_dir: Path = DATA_DIR,
) -> tuple[DataLoader, DataLoader]:
    """Creates deterministic train and test loaders over fixed subsets."""
    train_dataset, test_dataset = load_datasets(data_dir)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(train_dataset, range(train_samples)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(
        Subset(test_dataset, range(test_samples)),
        batch_size=batch_size,
    )
    return train_loader, test_loader


class MnistMlp(nn.Module):
    """A one-hidden-layer MLP mapping 28 x 28 images to ten logits."""

    def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.hidden = nn.Linear(28 * 28, hidden_size)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_size, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Returns [batch, 10] logits for a [batch, 1, 28, 28] image batch."""
        assert images.shape[1:] == torch.Size([1, 28, 28])
        flattened = images.flatten(1)
        hidden = self.activation(self.hidden(flattened))
        return self.output(hidden)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Trains for one epoch and returns the average cross-entropy loss."""
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="mean")
    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_samples += images.size(0)
        total_loss += loss.item() * images.size(0)
    return total_loss / total_samples


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    """Returns classification accuracy as a fraction in [0, 1]."""
    model.eval()
    correct_count = 0
    total_count = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct_count += (predictions == labels).sum().item()
            total_count += labels.size(0)
    return correct_count / total_count


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    learning_rate: float = LEARNING_RATE,
    epochs: int = EPOCHS,
) -> list[tuple[float, float]]:
    """Trains with Adam and returns [(train_loss, test_accuracy), ...]."""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[tuple[float, float]] = []
    for epoch in range(epochs + 1):
        if epoch>0:
            train_loss = train_epoch(model, train_loader, optimizer)
        else:
            train_loss = 99
        train_accuracy = evaluate(model, train_loader)
        test_accuracy = evaluate(model, test_loader)
        history.append((train_loss, test_accuracy))
        print(f"epoch {epoch}: loss={train_loss:.4f}, train_accuracy={train_accuracy:.4f}, test_accuracy={test_accuracy:.4f}")
    return history


def main() -> None:
    torch.manual_seed(SEED)
    train_loader, test_loader = load_loaders()
    model = MnistMlp()
    print(f"training on {TRAIN_SAMPLES} images, evaluating on {TEST_SAMPLES}")
    fit(model, train_loader, test_loader)


if __name__ == "__main__":
    main()
