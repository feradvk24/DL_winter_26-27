import torch
import torch.nn.functional as F

from dl_lib.nn.module import Module


class MaxPool2d(Module):
    def __init__(
        self,
        kernel_size: int,
        stride: int | None = None,
        padding: int = 0,
    ):
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.dim() == 3

        if unbatched:
            x = x.unsqueeze(0)

        x = F.pad(x, (self.padding, self.padding, self.padding, self.padding), value=float("-inf"))

        out_height = (x.shape[-2] - self.kernel_size) // self.stride + 1
        out_width = (x.shape[-1] - self.kernel_size) // self.stride + 1

        output = x.new_zeros((x.shape[0], x.shape[1], out_height, out_width))

        for row in range(out_height):
            for col in range(out_width):
                top = row * self.stride
                left = col * self.stride

                window = x[:, :, top: top + self.kernel_size, left: left + self.kernel_size]
                output[:, :, row, col] = window.amax(dim=(-2, -1))

        if unbatched:
            output = output.squeeze(0)

        return output
