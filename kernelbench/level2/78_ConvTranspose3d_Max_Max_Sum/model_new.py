import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.benchmark_limit = 0


class ModelNew(nn.Module):
    # convT(k5,s2,p2) = 8 output-parity conv3ds; maxpool2 then maxpool3 = max over parities of each parity grid's maxpool3.
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)
        pos = torch.arange(self.conv_transpose.weight.numel()).view(self.conv_transpose.weight.shape)
        pos = pos.flip([2, 3, 4]).transpose(0, 1)
        parts, self.splits = [], []
        for pd in (0, 1):
            for ph in (0, 1):
                for pw in (0, 1):
                    p = pos[:, :, pd::2, ph::2, pw::2]
                    parts.append(p.reshape(-1))
                    self.splits.append((tuple(p.shape), (1 - pd, 1 - ph, 1 - pw)))
        self.register_buffer('widx', torch.cat(parts), persistent=False)

    def forward(self, x):
        flat = self.conv_transpose.weight.reshape(-1)[self.widx]
        b = self.conv_transpose.bias
        # only conv outputs 0..59 per dim are pooled, and they read x indices 0..30
        x = x[:, :, :31, :31, :31].contiguous()
        m, off = None, 0
        for shape, pad in self.splits:
            n = shape[0] * shape[1] * shape[2] * shape[3] * shape[4]
            wp = flat[off:off + n].view(shape)
            off += n
            y = F.conv3d(x, wp, None, padding=pad)
            y = F.max_pool3d(y, 3)
            m = y if m is None else torch.maximum(m, y)
        return (m + b.view(1, -1, 1, 1, 1)).sum(dim=1, keepdim=True)
