import torch

from dl_lib.vision.conv import Conv1d


def main() -> int:
    torch.manual_seed(42)
    kernel_size = 3
    x = torch.randn(1, 12)

    reference = torch.nn.Conv1d(1, 1, kernel_size, bias=True)
    ours = Conv1d(1, 1, kernel_size)

    with torch.no_grad():
        ours.weight.copy_(reference.weight)
        ours.bias.copy_(reference.bias)

    actual = ours(x)
    expected = reference(x)

    print("Input shape:", tuple(x.shape))
    print("Our output shape:", tuple(actual.shape))
    print("Matches torch.nn.Conv1d:", torch.allclose(actual, expected, atol=1e-9))

    return 0
