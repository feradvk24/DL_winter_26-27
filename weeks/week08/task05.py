from time import perf_counter

import torch

from dl_lib.vision.conv import Conv2d


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(4, 3, 64, 64)

    config = {
        "in_channels": 3,
        "out_channels": 96,
        "kernel_size": 11,
        "stride": 4,
        "padding": 2,
    }

    dl_lib_conv2d = Conv2d(**config)
    torch_conv2d = torch.nn.Conv2d(**config)

    with torch.no_grad():
        dl_lib_conv2d.weight.copy_(torch_conv2d.weight)
        dl_lib_conv2d.bias.copy_(torch_conv2d.bias)

        dl_lib_conv2d(x)
        torch_conv2d(x)

        start = perf_counter()
        actual = dl_lib_conv2d(x)
        dl_lib_time = perf_counter() - start

        start = perf_counter()
        expected = torch_conv2d(x)
        torch_conv2d_time = perf_counter() - start

        speedup = dl_lib_time / torch_conv2d_time
        matches = torch.allclose(actual, expected, atol=1e-5)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"dl_lib Conv2d: {dl_lib_time:.4f}s")
        print(f"torch.nn.Conv2d: {torch_conv2d_time:.4f}s")
        print(f"Speedup: {speedup:.1f}x")
        print(f"Matches torch.nn.Conv2d: {matches}")

    return 0