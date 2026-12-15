import torch

from dl_lib.vision.alexnet import AlexNet


def main() -> int:
    model = AlexNet(in_channels=3)
    x = torch.randn(4, 3, 64, 64)
    print(f"Input shape: {tuple(x.shape)}")

    with torch.no_grad():
        features = model.features(x)

    print(f"features(x) output shape: {tuple(features.shape)}")

    return 0
