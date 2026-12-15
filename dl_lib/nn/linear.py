import torch

from dl_lib.nn.module import Module


class Linear(Module):
    def __init__(self, in_features: int, out_features: int):
        self.in_features = in_features
        self.out_features = out_features
        
        bound = 1/ in_features ** 0.5
        self.weight = torch.empty(out_features, in_features).uniform_(
            -bound, bound
        ).requires_grad_()
        self.bias = torch.empty(out_features).uniform_(
            -bound, bound
        ).requires_grad_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias

    def parameters(self) -> list[torch.Tensor]:
        return [self.weight, self.bias]

    def to(self, device: torch.device | str) -> "Linear":
        self.weight = self.weight.detach().to(device).requires_grad_()
        self.bias = self.bias.detach().to(device).requires_grad_()
        return self