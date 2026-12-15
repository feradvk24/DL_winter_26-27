import torch

from dl_lib.vision.pooling import MaxPool2d


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(2, 96, 15, 15)
    configurations = [
        {"kernel_size": 2, "stride": 2, "padding": 0},
        {"kernel_size": 3, "stride": 1, "padding": 1},
        {"kernel_size": 3, "stride": 2, "padding": 0},
    ]

    for config in configurations:
        pool = MaxPool2d(**config)
        reference = torch.nn.MaxPool2d(**config)
        actual = pool(x)
        expected = reference(x)

        print(f"Config: {config}")
        print(f"Output shape: {tuple(actual.shape)}")
        print(f"Matches torch.nn.MaxPool2d: {torch.equal(actual, expected)}")

    return 0
