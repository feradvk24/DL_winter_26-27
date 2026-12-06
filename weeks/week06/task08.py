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

    for history, name in zip([1.0, 0.01], ["large", "small"]):
        p = torch.tensor(1.0, requires_grad=True)
        optimizer = Adam([p], lr=0.01, weight_decay=0.1)
        # Seed the second moment to isolate the effect of different histories.
        optimizer.v[0].fill_(history)
        trajectory = [p.item()]

        for _ in range(100):
            optimizer.zero_grad()
            # Zero gradient lets only the L2-style weight decay act.
            p.grad = torch.zeros_like(p)
            optimizer.step()
            trajectory.append(p.item())

        print(f"Adam ({name} gradient history) final p: {p.item():.4f}")

    return 0
