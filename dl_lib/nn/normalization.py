import torch

from dl_lib.nn.module import Module


class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float=1e-5, momentum: float=0.1):
        self.eps = eps
        self.momentum = momentum
        self.gamma = torch.ones(num_features, requires_grad=True)
        self.beta = torch.zeros(num_features, requires_grad=True)
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            mean = x.mean(dim=0)
            variance = x.var(dim=0, unbiased=False)

            unbiased_variance = x.var(dim=0, unbiased=True)

            with torch.no_grad():
                self.running_mean = (
                    (1 - self.momentum) * self.running_mean + self.momentum * mean
                )
                self.running_var = (
                    (1 - self.momentum) * self.running_var + self.momentum * unbiased_variance
                )

        else:
            mean = self.running_mean
            variance = self.running_var

        normalized = (x - mean) / torch.sqrt(variance + self.eps)

        return self.gamma * normalized + self.beta

    def parameters(self) -> list:
        return [self.gamma, self.beta]


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float=1e-5):
        self.gamma = torch.ones(normalized_shape, requires_grad=True)
        self.beta = torch.zeros(normalized_shape, requires_grad=True)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, unbiased=False, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)

        return self.gamma * normalized + self.beta

    def parameters(self) -> list:
        return [self.gamma, self.beta]
