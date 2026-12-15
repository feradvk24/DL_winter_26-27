import torch

from dl_lib.vision.conv import Conv1d


def main() -> int:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 17)
    configurations = [
        {"kernel_size": 3, "stride": 2, "padding": 0},
        {"kernel_size": 3, "stride": 1, "padding": 2},
        {"kernel_size": 4, "stride": 3, "padding": 2},
    ]

    for config in configurations:
        reference = torch.nn.Conv1d(3, 4, **config)
        ours = Conv1d(3, 4, **config)

        with torch.no_grad():
            ours.weight.copy_(reference.weight)
            assert reference.bias is not None
            ours.bias.copy_(reference.bias)

        actual = ours(x)
        expected = reference(x)

        padded_length = x.shape[-1] + 2 * config["padding"]
        computed_length = (
            (padded_length - config["kernel_size"]) // config["stride"] + 1
        )
        matches = torch.allclose(actual, expected, atol=1e-5)

        print(
            f"Config: {config}",
            f"Computed output length: {computed_length}, ",
            f"reported: {actual.shape[-1]}",
            f"  Matches torch.nn.Conv1d: {matches}"
        )

    return 0