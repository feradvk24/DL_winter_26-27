"""
For usage in week 7 tasks, as a Linear module is not implemented yet 
"""
import torch

from dl_lib.nn.module import Module


class Affine(Module):
    def __init__(self, n_inputs: int, n_outputs: int):
        self.weight = torch.randn(
            n_inputs,
            n_outputs,
            requires_grad=True
        )
        self.bias = torch.zeros(n_outputs, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[torch.Tensor]:
        return [self.weight, self.bias]
