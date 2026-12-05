import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import SGD


def f(x: torch.Tensor) -> torch.Tensor:
    return x**4 + x**3 - 5 * x**2


def main() -> int:
    x = torch.tensor(2.0, requires_grad=True)
    optimizer = SGD([x], lr=0.01)
    steps = 100
    trajectory = [x.item()]

    for _ in range(steps):
        optimizer.zero_grad()
        loss = f(x)
        loss.backward()
        optimizer.step()
        trajectory.append(x.item())

    print(f"Plain SGD final x: {x.item():.4f}, f(x) = {f(x).item():.4f}")

    curve_x = torch.linspace(-3, 3, 500)
    trajectory_x = torch.tensor(trajectory)
    plt.plot(curve_x, f(curve_x))
    plt.plot(trajectory_x, f(trajectory_x), "o-")
    plt.show()

    return 0
