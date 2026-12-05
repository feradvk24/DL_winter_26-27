import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD
from weeks.week06.task03 import f


def ravine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 10 * x**2 + 0.1 * y**2


def main() -> int:
    curve_x = torch.linspace(-3, 2.5, 500)
    plt.figure(figsize=(8, 6))
    plt.plot(curve_x, f(curve_x), color="gray", label="f(x) = x^4 + x^3 - 5x^2")

    for momentum, name in [(0.0, "Plain"), (0.9, "Momentum")]:
        x = torch.tensor(2.0, requires_grad=True)
        optimizer = SGD([x], lr=0.02, momentum=momentum)
        trajectory = [x.item()]

        for _ in range(150):
            optimizer.zero_grad()
            loss = f(x)
            loss.backward()
            optimizer.step()
            trajectory.append(x.item())

        print(f"{name} SGD final x: {x.item():.4f}, f(x) = {f(x).item():.4f}")
        trajectory_x = torch.tensor(trajectory)
        plt.plot(trajectory_x, f(trajectory_x), "o-", markersize=3,
                 label=f"SGD (momentum={momentum})")

    plt.title("SGD trajectory with and without momentum")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()

    x = torch.tensor(4.0, requires_grad=True)
    y = torch.tensor(4.0, requires_grad=True)
    optimizer = SGD([x, y], lr=0.09, momentum=0.9)
    trajectory = [(x.item(), y.item())]

    for _ in range(80):
        optimizer.zero_grad()
        loss = ravine(x, y)
        loss.backward()
        optimizer.step()
        trajectory.append((x.item(), y.item()))

    print(f"Momentum SGD on ravine final: x={x.item():.4f}, y={y.item():.4f}")

    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-4.5, 4.5, 200),
        torch.linspace(-4.5, 4.5, 200),
        indexing="xy",
    )
    trajectory_xy = torch.tensor(trajectory)
    plt.figure(figsize=(8, 6))
    plt.contour(grid_x, grid_y, ravine(grid_x, grid_y), levels=30, cmap="Greys")
    plt.plot(trajectory_xy[:, 0], trajectory_xy[:, 1], "o-", color="orange",
             markersize=3, label="SGD (momentum=0.9)")
    plt.scatter(x.item(), y.item(), color="tab:orange", marker="X", s=70,
                label="Final position")
    plt.title("SGD with momentum zig-zagging in a steep, narrow ravine")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return 0
