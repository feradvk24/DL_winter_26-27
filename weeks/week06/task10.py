from copy import deepcopy

import torch

from dl_lib.optim.optimizers import SGD, AdaGrad, Adam, AdamW, RMSprop


def main() -> int:
    torch.manual_seed(2)

    x = torch.linspace(-5, 5, 100)
    noise = 0.5 * torch.randn_like(x)
    y = 2.5 * x - 1.0 + noise

    w = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    sgd = SGD([deepcopy(w), deepcopy(b)], lr=0.01)
    adagrad = AdaGrad([deepcopy(w), deepcopy(b)], lr=0.1)
    rmsprop = RMSprop([deepcopy(w), deepcopy(b)], lr=0.05)
    adam = Adam([deepcopy(w), deepcopy(b)], lr=0.1, weight_decay=0.01)
    adamw = AdamW([deepcopy(w), deepcopy(b)], lr=0.1, weight_decay=0.01)

    optimizers = [sgd, adagrad, rmsprop, adam, adamw]

    for _ in range(50):
        for optimizer in optimizers:
            w, b = optimizer.params
            optimizer.zero_grad()
            predictions = w * x + b
            loss = ((predictions - y) ** 2).mean()
            loss.backward()
            optimizer.step()

    results = []

    with torch.no_grad():
        baseline_loss = ((y.mean() - y) ** 2).mean().item()
        print(f"{'optimizer':<12} {'final loss':>12} {'vs baseline':>14}")
        print(f"{'baseline':<12} {baseline_loss:12.5f} {0.0:+13.1f}%")

        for optimizer in optimizers:
            w, b = optimizer.params
            predictions = w * x + b
            final_loss = ((predictions - y) ** 2).mean().item()
            percent_change = 100 * (final_loss - baseline_loss) / baseline_loss
            name = type(optimizer).__name__
            results.append((name, final_loss))
            print(f"{name:<12} {final_loss:12.5f} {percent_change:+13.1f}%")

    best_name, best_loss = min(results, key=lambda result: result[1])
    print(f"Best optimizer: {best_name} (final loss = {best_loss:.5f})")

    return 0
