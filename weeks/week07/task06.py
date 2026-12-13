import matplotlib.pyplot as plt
import torch

from dl_lib.nn.normalization import BatchNorm1d


def main() -> int:
    generator = torch.Generator().manual_seed(42)

    x_fixed = torch.tensor([[1.0]])

    batch_norm = BatchNorm1d(1)
    batch_norm.train()

    batch_sizes = [64, 8, 2]
    standard_deviations = []

    for batch_size in batch_sizes:
        fixed_outputs = []

        for trial in range(30):
            values = torch.randn(
                batch_size - 1, 1, generator=generator
            )

            batch = torch.cat([x_fixed, values], dim=0)

            with torch.no_grad():
                output = batch_norm(batch)

            fixed_outputs.append(output[0, 0].item())

        std = torch.tensor(fixed_outputs).std().item()
        standard_deviations.append(std)

        print(
            f"Batch size {batch_size}: "
            f"std across 30 random batches = {std:.4f}"
        )

    plt.plot(batch_sizes, standard_deviations, "o-")
    plt.xlabel("Batch size")
    plt.ylabel("Standard deviation of fixed example's output")
    plt.title("BatchNorm output depends on batch companions")
    plt.tight_layout()
    plt.show()

    return 1