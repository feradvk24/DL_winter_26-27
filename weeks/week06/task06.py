import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdaGrad, SGD


def ravine(x, y):
    return 10 * x**2 + 0.1 * y**2


def main() -> int:
    x = torch.tensor([4.0], requires_grad=True)
    y = torch.tensor([4.0], requires_grad=True)

    sgd_optimizer = SGD([x, y], lr=0.09, momentum=0.9)
    sgd_trajectory = [(x.item(), y.item())]

    for _ in range(80):
        sgd_optimizer.zero_grad()
        loss = ravine(x, y)
        loss.backward()
        sgd_optimizer.step()
        sgd_trajectory.append((x.item(), y.item()))

    print(f"SGD (momentum) final: x={x.item():.4f}, y={y.item():.4f}")

    x = torch.tensor([4.0], requires_grad=True)
    y = torch.tensor([4.0], requires_grad=True)
    ada_optimizer = AdaGrad([x, y], lr=1.0)
    adagrad_trajectory = [(x.item(), y.item())]

    for _ in range(80):
        ada_optimizer.zero_grad()
        loss = ravine(x, y)
        loss.backward()
        ada_optimizer.step()
        adagrad_trajectory.append((x.item(), y.item()))

    print(f"AdaGrad final: x={x.item():.4f}, y={y.item():.4f}")

    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-4.5, 4.5, 200),
        torch.linspace(-4.5, 4.5, 200),
        indexing="xy",
    )
    plt.figure(figsize=(8, 6))
    plt.contour(grid_x, grid_y, ravine(grid_x, grid_y), levels=30, cmap="Greys")

    for trajectory, label, color in [
        (sgd_trajectory, "SGD (momentum=0.9)", "tab:orange"),
        (adagrad_trajectory, "AdaGrad", "tab:green"),
    ]:
        points = torch.tensor(trajectory)
        plt.plot(points[:, 0], points[:, 1], "o-", color=color,
                 markersize=2, label=label)
        plt.scatter(points[-1, 0], points[-1, 1], color=color, marker="X", s=70)

    plt.title("AdaGrad vs. SGD with momentum on an elongated ravine")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(8, 6))
    for spike, name, color in [
        (False, "no spike", "green"),
        (True, "early spike", "red"),
    ]:
        x = torch.tensor(5.0, requires_grad=True)
        optimizer = AdaGrad([x], lr=0.5)
        trajectory = [x.item()]

        for step in range(150):
            optimizer.zero_grad()
            loss = 0.5 * x**2
            loss.backward()
            if spike and step == 0:
                # Only the first gradient is enlarged.
                x.grad.mul_(50)
            optimizer.step()
            trajectory.append(x.item())

        print(f"AdaGrad ({name}) final x: {x.item():.4f}")
        plt.plot(trajectory, color=color,
                 label=f"AdaGrad ({name}), final x={x.item():.4f}")

    plt.title("AdaGrad stalls after one unusually large early gradient")
    plt.xlabel("step")
    plt.ylabel("x")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return 0
