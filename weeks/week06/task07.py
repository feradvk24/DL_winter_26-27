import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdaGrad, RMSprop


def function(x):
    return 0.5 * x**2


def main() -> int:
    plt.figure(figsize=(8, 6))
    for optimizer_class in [AdaGrad, RMSprop]:
        x = torch.tensor(5.0, requires_grad=True)
        optimizer = optimizer_class([x], lr=0.5)
        trajectory = [x.item()]

        for step in range(150):
            optimizer.zero_grad()
            loss = function(x)
            loss.backward()
            if step == 0:
                x.grad.mul_(50)
            optimizer.step()
            trajectory.append(x.item())

        print(f"{optimizer_class.__name__} (early spike) final x: {x.item():.4f}")
        color = "green" if optimizer_class is AdaGrad else "mediumpurple"
        plt.plot(trajectory, color=color, label=f"{optimizer_class.__name__} (early spike)")

    plt.title("RMSprop recovers from an early gradient spike where AdaGrad stalls")
    plt.xlabel("step")
    plt.ylabel("x")
    plt.legend()
    plt.tight_layout()

    # RMSprop with the exact gradient.
    x = torch.tensor(5.0, requires_grad=True)
    optimizer = RMSprop([x], lr=0.1)
    clean_trajectory = [x.item()]

    for _ in range(100):
        optimizer.zero_grad()
        loss = function(x)
        loss.backward()
        optimizer.step()
        clean_trajectory.append(x.item())

    print(f"RMSprop (clean gradient) final x: {x.item():.4f}")

    # RMSprop with random noise added to every gradient.
    x = torch.tensor(5.0, requires_grad=True)
    optimizer = RMSprop([x], lr=0.1)
    torch.manual_seed(42)
    noisy_trajectory = [x.item()]

    for _ in range(100):
        optimizer.zero_grad()
        loss = function(x)
        loss.backward()
        x.grad.add_(torch.randn(()))
        optimizer.step()
        noisy_trajectory.append(x.item())

    print(f"RMSprop (noisy gradient) final x: {x.item():.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(clean_trajectory, color="purple", label="RMSprop (clean gradient)")
    plt.plot(noisy_trajectory, color="red", label="RMSprop (noisy gradient)")
    plt.title("RMSprop jitters around the minimum under noisy gradients")
    plt.xlabel("step")
    plt.ylabel("x")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return 0
