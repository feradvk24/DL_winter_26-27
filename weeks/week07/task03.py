import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.dropout import Dropout
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizers import SGD
from weeks.week07.affine import Affine


def main() -> int:
    data_generator = torch.Generator().manual_seed(42)
    weight_generator = torch.Generator().manual_seed(43)

    true_weights = torch.randn(10, 1, generator=weight_generator)

    x_train = torch.randn(20, 10, generator=data_generator)
    train_noise = 0.1 * torch.randn(20, 1, generator=data_generator)
    y_train = x_train @ true_weights + train_noise

    x_test = torch.randn(200, 10, generator=data_generator)
    test_noise = 0.1 * torch.randn(200, 1, generator=data_generator)
    y_test = x_test @ true_weights + test_noise

    torch.manual_seed(44)
    model = Sequential(
        Affine(10, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 64),
        Tanh(),
        Dropout(p=0.5),
        Affine(64, 1),
    )

    optimizer = SGD(model.parameters(), lr=0.01)

    train_losses = []
    test_losses = []

    for epoch in range(300):
        model.train()
        optimizer.zero_grad()

        predictions = model(x_train)
        loss = ((predictions - y_train) ** 2).mean()

        train_losses.append(loss.item())

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            test_predictions = model(x_test)
            test_loss = ((test_predictions - y_test) ** 2).mean()

        test_losses.append(test_loss.item())

    print(
        f"With Dropout: train loss = {train_losses[-1]:.4f}, "
        f"test loss = {test_losses[-1]:.4f}"
    )

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, label="Train loss (20 examples)")
    plt.plot(epochs, test_losses, label="Test loss (200 examples)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("MLP with Dropout on a tiny training set")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return 0