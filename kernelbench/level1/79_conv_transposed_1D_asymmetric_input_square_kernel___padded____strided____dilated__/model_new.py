import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x):
        c = self.conv1d_transpose
        b = c.bias if c.bias is not None else c.weight
        return cuda_extension.ct_fwd(x.contiguous(), c.weight.contiguous(), b, int(c.bias is not None), c.stride[0], c.padding[0], c.dilation[0], c.output_padding[0])
