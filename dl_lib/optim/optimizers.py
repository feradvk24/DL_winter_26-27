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


class Adam(Optimizer):
    def __init__(
        self,
        params: list[torch.Tensor],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0
    ):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = [torch.zeros_like(param) for param in self.params]
        self.v = [torch.zeros_like(param) for param in self.params]
        self.t = 0


    def step(self) -> None:
        self.t += 1

        with torch.no_grad():
            for param, m, v in zip(self.params, self.m, self.v):
                if param.grad is not None:
                    grad = param.grad

                    if self.weight_decay != 0:
                        grad = grad + self.weight_decay * param

                    m.mul_(self.beta1).add_((1 - self.beta1) * grad)
                    v.mul_(self.beta2).add_((1 - self.beta2) * grad**2)
                    
                    m_hat = m / (1 - self.beta1**self.t)
                    v_hat = v / (1 - self.beta2**self.t)

                    param.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


class AdamW(Adam):
    def step(self) -> None:
        self.t += 1

        with torch.no_grad():
            for param, m, v in zip(self.params, self.m, self.v):
                if param.grad is not None:
                    grad = param.grad + self.weight_decay * param

                    if self.weight_decay != 0:
                        grad = grad + self.weight_decay * param

                    m.mul_(self.beta1).add_((1 - self.beta1) * grad)
                    v.mul_(self.beta2).add_((1 - self.beta2) * grad**2)
                    
                    m_hat = m / (1 - self.beta1**self.t)
                    v_hat = v / (1 - self.beta2**self.t)

                    decay = self.lr * self.weight_decay * param

                    param.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

                    if self.weight_decay != 0:
                        param.sub_(decay)