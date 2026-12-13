import matplotlib.pyplot as plt
import torch

from dl_lib.nn.activations import Tanh
from dl_lib.nn.normalization import BatchNorm1d
from dl_lib.nn.sequential import Sequential
from dl_lib.optim.optimizers import SGD
from weeks.week07.affine import Affine


def main() -> int:
    # Step 1: Demonstrate one BatchNorm layer.
    generator = torch.Generator().manual_seed(42)
    x = 4 * torch.randn(8, 3, generator=generator) + 2

    batch_norm = BatchNorm1d(3)

    print("gamma =", batch_norm.gamma)
    print("beta  =", batch_norm.beta)
    print("Input feature means =", x.mean(dim=0))
    print("Input feature variances =", x.var(dim=0, unbiased=False))

    print("Before any forward call:")
    print("running_mean =", batch_norm.running_mean)
    print("running_var  =", batch_norm.running_var)

    batch_norm.train()
    output = batch_norm(x)

    print("Training output feature means =", output.mean(dim=0))
    print(
        "Training output feature variances =",
        output.var(dim=0, unbiased=False),
    )

    print("After one training call:")
    print("running_mean =", batch_norm.running_mean)
    print("running_var  =", batch_norm.running_var)

    batch_norm.eval()
    evaluation_output = batch_norm(x)
    print(
        "Evaluation output feature means =",
        evaluation_output.mean(dim=0),
    )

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
        model.append(BatchNorm1d(32))
        model.append(Tanh())

    model.append(Affine(32, 1))

    with torch.no_grad():
        for module in model.modules:
            if isinstance(module, Affine):
                module.weight.mul_(0.1)
                module.bias.zero_()

    optimizer = SGD(model.parameters(), lr=0.01)
    losses = []

    model.train()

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
            gradient_magnitudes.append(
                module.weight.grad.abs().mean().item()
            )

    print(
        f"With BatchNorm1d: loss[0] = {losses[0]:.4f}, "
        f"loss[25] = {losses[25]:.4f}, "
        f"loss[-1] = {losses[-1]:.4f}"
    )
    print(
        "With BatchNorm1d: gradient magnitude per layer =",
        gradient_magnitudes,
    )

    plt.plot(range(1, 14), gradient_magnitudes, "o-")
    plt.yscale("log")
    plt.xlabel("Layer")
    plt.ylabel("Mean absolute weight gradient")
    plt.title("MLP with BatchNorm")
    plt.tight_layout()
    plt.show()

    return 0