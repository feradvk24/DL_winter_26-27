import torch

from dl_lib.vision.conv import Conv1d


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 20)

    torch_conv = torch.nn.Conv1d(in_channels=3, out_channels=4, kernel_size=5)
    dl_lib_conv = Conv1d(in_channels=3, out_channels=4, kernel_size=5)


    with torch.no_grad():
        dl_lib_conv.weight.copy_(torch_conv.weight)
        dl_lib_conv.bias.copy_(torch_conv.bias)

    actual = dl_lib_conv(x)
    expected = torch_conv(x)

    print("Copied torch.nn.Conv1d's weight and bias into our Conv1d.")
    print("Input shape:", tuple(x.shape))
    print("Our output shape:", tuple(actual.shape))
    print("Matches torch.nn.Conv1d:", torch.allclose(actual, expected, atol=1e-5))

    return 0    