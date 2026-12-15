import torch

from dl_lib.nn.module import Module


class Conv1d(Module):
    def __init__(
        self,
        in_channels: int=1,
        out_channels: int=1,
        kernel_size: int=1,
        stride: int=1,
        padding: int=0
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        k = 1 / (in_channels * kernel_size)
        bound = k ** 0.5

        self.weight = torch.empty(out_channels, in_channels, kernel_size).uniform_(-bound, bound).requires_grad_()
        self.bias = torch.empty(out_channels).uniform_(-bound, bound).requires_grad_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.dim() == 2

        if unbatched:
            x = x.unsqueeze(0)
        
        x = torch.nn.functional.pad(x, (self.padding, self.padding))
        output_length = (x.shape[-1] - self.kernel_size) // self.stride + 1

        output = x.new_zeros(x.shape[0], self.out_channels, output_length)

        for example in range(x.shape[0]):
            for channel in range(self.out_channels):
                for position in range(output_length):
                    start = position * self.stride

                    window = x[
                        example, :, start : start + self.kernel_size
                    ]

                    output[example, channel, position] = (
                        window * self.weight[channel]
                    ).sum() + self.bias[channel]
            
        if unbatched:
            output = output.squeeze(0)

        return output


    def parameters(self) -> list[torch.Tensor]:
        return [self.weight, self.bias]


class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        k = in_channels * kernel_size * kernel_size
        bound = 1 / k ** 0.5

        self.weight = torch.empty(
            out_channels, in_channels, kernel_size, kernel_size
        ).uniform_(-bound, bound).requires_grad_()
        self.bias = torch.empty(out_channels).uniform_(
            -bound, bound
        ).requires_grad_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.dim() == 3
        if unbatched:
            x = x.unsqueeze(0)

        x = torch.nn.functional.pad(
        x, (self.padding, self.padding, self.padding, self.padding)
    )

        output_height = (x.shape[-2] - self.kernel_size) // self.stride + 1
        output_width = (x.shape[-1] - self.kernel_size) // self.stride + 1
        output = x.new_zeros(
            (x.shape[0], self.out_channels, output_height, output_width)
        )

        for example in range(x.shape[0]):
            for channel in range(self.out_channels):
                for row in range(output_height):
                    for col in range(output_width):
                        top = row * self.stride
                        left = col * self.stride

                        window = x[example, :, top:top + self.kernel_size, left:left+self.kernel_size]

                        output[example, channel, row, col] = (
                        window * self.weight[channel]).sum() + self.bias[channel]

        if unbatched:
            output = output.squeeze(0)

        return output

    def parameters(self) -> list[torch.Tensor]:
        return [self.weight, self.bias]
