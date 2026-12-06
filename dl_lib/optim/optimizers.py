import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        momentum: float = 0.0        
    ):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = [torch.zeros_like(param) for param in self.params]

    def step(self) -> None:
        with torch.no_grad():
            for param, velocity in zip(self.params, self.velocities):
                if param.grad is not None:
                    velocity.mul_(self.momentum).add_(param.grad)
                    param.sub_(self.lr * velocity)


class AdaGrad(Optimizer):
    def __init__(self, params: list[torch.Tensor], lr: float, eps: float = 1e-10):
        super().__init__(params, lr)
        self.eps = eps
        self.accumulators = [torch.zeros_like(param) for param in self.params]

    def step(self) -> None:
        with torch.no_grad():
            for param, accumulator in zip(self.params, self.accumulators):
                if param.grad is not None:
                    accumulator.add_(param.grad**2)
                    param.sub_(self.lr * param.grad / (accumulator.sqrt() + self.eps))


class RMSprop(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        alpha: float = 0.99,
        eps: float = 1e-8
    ):
        super().__init__(params, lr)
        self.alpha = alpha
        self.eps = eps
        self.accumulators = [torch.zeros_like(param) for param in self.params]

    def step(self) -> None:
        with torch.no_grad():
            for param, accumulator in zip(self.params, self.accumulators):
                if param.grad is not None:
                    accumulator.mul_(self.alpha).add_((1 - self.alpha) * param.grad**2)
                    param.sub_(self.lr * param.grad / (accumulator.sqrt() + self.eps))
