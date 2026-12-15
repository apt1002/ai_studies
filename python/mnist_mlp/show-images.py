import torch
from torchvision import datasets, transforms, utils

dataset = datasets.MNIST(
    root="data",
    train=False,
    download=False,
    transform=transforms.ToTensor(),
)
images = torch.stack([dataset[i][0] for i in range(16)])
utils.save_image(images, "mnist-grid.png", nrow=4, padding=2)
