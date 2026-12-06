import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdamW


def main() -> int:
    plt.figure(figsize=(8, 6))

    for history, name, style in zip(
        [1.0, 0.01], ["large", "small"], ["-", "--"]
    ):
        p = torch.tensor(1.0, requires_grad=True)
        optimizer = AdamW([p], lr=0.01, weight_decay=0.1)
        optimizer.v[0].fill_(history)
        trajectory = [p.item()]

        for _ in range(150):
            optimizer.zero_grad()
            p.grad = torch.zeros_like(p)
            optimizer.step()
            trajectory.append(p.item())

        print(f"AdamW ({name} gradient history) final p: {p.item():.4f}")
        color = "blue" if name == "large" else "red"
        plt.plot(trajectory, style, color=color,
                 label=f"AdamW ({name} gradient history)")

    plt.title("AdamW decays both parameters by the same portion")
    plt.xlabel("step")
    plt.ylabel("p")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

    return 0
