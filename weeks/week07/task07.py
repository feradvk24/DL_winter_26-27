import matplotlib.pyplot as plt
import torch

from dl_lib.nn.normalization import LayerNorm


def main() -> int:
    generator = torch.Generator().manual_seed(42)

    x_fixed = torch.tensor([[1.0]])

    layer_norm = LayerNorm(1)

    layer_norm.train()
    training_output = layer_norm(x_fixed)

    layer_norm.eval()
    evaluation_output = layer_norm(x_fixed)

    print("x =", x_fixed)
    print("Training output =", training_output)
    print("Evaluation output =", evaluation_output)
    print(
        "Identical regardless of mode:",
        torch.equal(training_output, evaluation_output),
    )

    layer_norm.train()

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
                output = layer_norm(batch)

            fixed_outputs.append(output[0, 0].item())

        std = torch.tensor(fixed_outputs).std().item()
        standard_deviations.append(std)

        print(
            f"Batch size {batch_size}: "
            f"std across 30 random batches = {std:.4f}"
        )

    plt.plot(batch_sizes, standard_deviations, "o-")
    plt.xlabel("Batch size")
    plt.ylabel("Std of normalized output for the same example")
    plt.tight_layout()
    plt.show()

    return 0
