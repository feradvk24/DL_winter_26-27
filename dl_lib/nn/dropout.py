import torch

from dl_lib.nn.module import Module


class Dropout(Module):
    def __init__(self, p: float = 0.5):
        if not 0.0 < p < 1:
            raise ValueError("Probability must be between 0 and 1")
        
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x

        if self.p == 1.0:
            return torch.zeros_like(x)

        random_values = torch.rand_like(x)

        return torch.where(
            random_values < self.p,
            0.0,
            x / (1.0 - self.p),
        )


        

