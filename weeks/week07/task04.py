import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizers import SGD
from weeks.week07.affine import Affine


def main() -> int:
    data_generator = torch.Generator().manual_seed(42)
    weight_generator = torch.Generator().manual_seed(43)

    true_weights = torch.randn(10, 1, generator=weight_generator)

    x_train = torch.randn(128, 10, generator=data_generator)
    y_train = x_train @ true_weights

    torch.manual_seed(44)

    model = Sequential()

    for index in range(12):
        n_inputs = 10 if index == 0 else 32
        model.append(Affine(n_inputs, 32))
        model.append(Tanh())

    model.append(Affine(32, 1))

    for module in model.modules:
        if isinstance(module, Affine):
            with torch.no_grad():
                module.weight.mul_(0.1)
                module.bias.zero_()

    optimizer = SGD(model.parameters(), lr=0.01)
    losses = []

    for epoch in range(50):
        optimizer.zero_grad()

        predictions = model(x_train)
        loss = ((predictions - y_train) ** 2).mean()

        losses.append(loss.item())

        loss.backward()
        optimizer.step()

    gradient_magnitudes = []
    for module in model.modules:
        if isinstance(module, Affine):
            gradient_magnitudes.append(module.weight.grad.abs().mean().item())

    print(
        f"Without BatchNorm1d: loss[0] = {losses[0]:.4f}, "
        f"loss[25] = {losses[25]:.4f}, loss[-1] = {losses[-1]:.4f}"
    )
    print(
        "Without BatchNorm1d: gradient magnitude per layer =",
        gradient_magnitudes,
    )

    layer_numbers = range(1, len(gradient_magnitudes) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(layer_numbers, gradient_magnitudes, marker="o")
    plt.yscale("log")
    plt.xticks(layer_numbers)
    plt.xlabel("Layer (1–12 = hidden, 13 = output)")
    plt.ylabel("Mean absolute weight gradient (log scale)")
    plt.title("Gradients of a deep plain MLP")
    plt.tight_layout()
    plt.show()

    return 0
