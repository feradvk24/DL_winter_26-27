import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import Adam, RMSprop


def function(x):
    return 0.5 * x**2


def main() -> int:
    # RMSprop with noisy gradients.
    x = torch.tensor(5.0, requires_grad=True)
    optimizer = RMSprop([x], lr=0.1)
    torch.manual_seed(42)
    rmsprop_trajectory = [x.item()]

    for _ in range(100):
        optimizer.zero_grad()
        loss = function(x)
        loss.backward()
        x.grad.add_(torch.randn(()))
        optimizer.step()
        rmsprop_trajectory.append(x.item())

    print(f"RMSprop (noisy gradient) final x: {x.item():.4f}")

    x = torch.tensor(5.0, requires_grad=True)
    optimizer = Adam([x], lr=0.1)
    torch.manual_seed(42)
    adam_trajectory = [x.item()]

    for _ in range(100):
        optimizer.zero_grad()
        loss = function(x)
        loss.backward()
        x.grad.add_(torch.randn(()))
        optimizer.step()
        adam_trajectory.append(x.item())

    print(f"Adam (noisy gradient) final x: {x.item():.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(rmsprop_trajectory, color="red",
             label=f"RMSprop, final x={rmsprop_trajectory[-1]:.4f}")
    plt.plot(adam_trajectory, color="blue",
             label=f"Adam, final x={adam_trajectory[-1]:.4f}")
    plt.title("RMSprop vs. Adam with the same gradient noise")
    plt.xlabel("step")
    plt.ylabel("x")
    plt.legend()
    plt.tight_layout()

    plt.figure(figsize=(8, 6))
    for history, name in zip([1.0, 0.01], ["large", "small"]):
        p = torch.tensor(1.0, requires_grad=True)
        optimizer = Adam([p], lr=0.01, weight_decay=0.1)
        optimizer.v[0].fill_(history)
        trajectory = [p.item()]

        for _ in range(100):
            optimizer.zero_grad()
            p.grad = torch.zeros_like(p)
            optimizer.step()
            trajectory.append(p.item())

        print(f"Adam ({name} gradient history) final p: {p.item():.4f}")
        plt.plot(trajectory,
                 label=f"{name.capitalize()} history, final p={p.item():.4f}")

    plt.title("Adam's L2-style weight decay depends on gradient history")
    plt.xlabel("step")
    plt.ylabel("p")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return 0
