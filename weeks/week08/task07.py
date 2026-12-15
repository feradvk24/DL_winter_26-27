from time import perf_counter

import torch

from dl_lib.nn.linear import Linear


def compare_layers(
    in_features: int, out_features: int
) -> tuple[Linear, torch.nn.Linear, torch.Tensor]:
    x = torch.randn(4, in_features)
    ours = Linear(in_features, out_features)
    reference = torch.nn.Linear(in_features, out_features)

    with torch.no_grad():
        ours.weight.copy_(reference.weight)
        assert reference.bias is not None
        ours.bias.copy_(reference.bias)
        actual = ours(x)
        expected = reference(x)

    print(f"Config: in_features={in_features}, out_features={out_features}")
    print(f"Output shape: {tuple(actual.shape)}")
    print(f"Matches torch.nn.Linear: {torch.allclose(actual, expected, atol=1e-5)}")

    return ours, reference, x


def main() -> int:
    torch.manual_seed(42)
    first_config = (256, 1024)
    ours, reference, x = compare_layers(*first_config)

    for in_features, out_features in [(1024, 1024), (1024, 10)]:
        compare_layers(in_features, out_features)

    with torch.no_grad():
        # Warm up
        ours(x)
        reference(x)

        start = perf_counter()
        actual = ours(x)
        our_time = perf_counter() - start

        start = perf_counter()
        expected = reference(x)
        reference_time = perf_counter() - start

    print(f"Timing on in_features={first_config[0]}, out_features={first_config[1]}:")
    print(f"Our Linear: {our_time:.6f}s")
    print(f"torch.nn.Linear: {reference_time:.6f}s")
    print(f"Speedup: {our_time / reference_time:.2f}x")
    print(f"Matches torch.nn.Linear: {torch.allclose(actual, expected, atol=1e-5)}")

    return 0
