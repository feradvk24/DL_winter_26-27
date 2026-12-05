import random

import torch

from dl_lib.optim.optimizers import SGD
from weeks.week06.task03 import f


def main() -> int:
    rng = random.Random(1)
    results = []

    print(f"{'lr':>8} {'momentum':>10} {'final x':>10} {'f(x)':>10}")
    for _ in range(8):
        lr = rng.uniform(0.005, 0.05)
        momentum = rng.uniform(0.0, 0.97)
        x = torch.tensor(2.0, requires_grad=True)
        optimizer = SGD([x], lr=lr, momentum=momentum)

        for _ in range(200):
            optimizer.zero_grad()
            loss = f(x)
            loss.backward()
            optimizer.step()

        final_x = x.item()
        final_loss = f(x).item()
        results.append((lr, momentum, final_x, final_loss))
        print(f"{lr} {momentum} {final_x} {final_loss}")

    lr, momentum, final_x, final_loss = min(results, key=lambda result: result[3])
    print(f"Best config: lr={lr}, momentum={momentum} "
          f"-> x={final_x}, f(x)={final_loss}")

    return 0
