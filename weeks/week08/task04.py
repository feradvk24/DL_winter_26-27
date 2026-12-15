import torch

from dl_lib.vision.conv import Conv2d


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 64, 64)
    configurations = [
        {"in_channels": 3, "out_channels": 4, "kernel_size": 3, "stride": 1, "padding": 0},
        {"in_channels": 3, "out_channels": 4, "kernel_size": 5, "stride": 2, "padding": 2},
        {"in_channels": 3, "out_channels": 96, "kernel_size": 11, "stride": 4, "padding": 2},
    ]

    for config in configurations:
        reference = torch.nn.Conv2d(**config)
        dl_lib_conv2d = Conv2d(**config)

        with torch.no_grad():
            dl_lib_conv2d.weight.copy_(reference.weight)
            dl_lib_conv2d.bias.copy_(reference.bias)
            actual = dl_lib_conv2d(x)
            expected = reference(x)

        matches = actual.shape == expected.shape and torch.allclose(actual, expected, atol=1e-5)
        print(f"Config: {config}")
        print(f"Output shape: {tuple(actual.shape)}")
        print(f"Matches torch.nn.Conv2d: {matches}")

    return 0
