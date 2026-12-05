import torch

from dl_lib.optim.optimizer import Optimizer


class SGD(Optimizer):
    def step(self) -> None:
        with torch.no_grad():
            for param in self.params:
                if param.grad is not None:
                    param.sub_(self.lr * param.grad)