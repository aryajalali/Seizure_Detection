import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm


class HardSigmoid(nn.Module):
    # y = clip(alpha * x + 0.5, 0, 1)
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return torch.clamp(torch.relu(self.alpha * x + 0.5), 0.0, 1.0)
    

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        # self.conv1 = nn.Sequential(
        #     SequentialPadding2D(padding_size = padding),
        #     nn.Conv2d(2, 1, kernel_size, padding=0, bias=False)
        # )
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = HardSigmoid(alpha=1.0)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class ChannelAttention(nn.Module):

    def __init__(self, in_planes, ratio=4):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = HardSigmoid(alpha=1.0)

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class cbam_block(nn.Module):

    def __init__(self, channel, ratio=4, kernel_size=3):
        super(cbam_block, self).__init__()
        self.channelattention = ChannelAttention(channel, ratio=ratio)
        self.spatialattention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channelattention(x)
        x = x * self.spatialattention(x)
        return x

def channel_shuffle(x, groups):

    # input shape: [batch_size, channels, H, W]
    batch, channels, height, width = x.size()
    channels_per_group = channels // groups
    x = x.view(batch, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batch, channels, height, width)
    return x

class ChannelShuffle(nn.Module):

    def __init__(self, channels, groups):
        super(ChannelShuffle, self).__init__()
        if channels % groups != 0:
            raise ValueError("The number of channels must be divisible by the number of groups.")
        self.groups = groups

    def forward(self, x):
        return channel_shuffle(x, self.groups)

def Computing_mean(x, mask):

    mask = torch.count_nonzero(mask, dim=2)
    mask = torch.unsqueeze(mask, dim=2)
    x = x.sum(dim=2, keepdim=True)
    x = x / mask
    return x

class CNN_HW(nn.Module):

    def __init__(self, F1: int = 16, classes_num: int = 2, D: int = 2, compress = "group", compress_ratio = 0.5):

        super(CNN_HW, self).__init__()
        self.drop_out = 0.25

        self.ratio = compress_ratio
        
        self.compress = compress

        self.att = cbam_block(D * F1)

        self.threshold = None

        self.gated_count = 0
        self.total_count = 0

        self.block_1 = nn.Sequential(
            nn.ZeroPad2d((14, 0, 0, 0)), # 7,7
            nn.Conv2d(
                in_channels=1,
                out_channels=F1,
                kernel_size=(1, 16), # 1,16
                stride=(1, 2), # 1,2
                bias=False
            ),
            nn.BatchNorm2d(F1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d((1, 8))
        )
        self.block_2 = nn.Sequential(
            nn.ZeroPad2d((14, 0, 0, 0)), # 7,7
            nn.Conv2d(
                in_channels=F1,
                out_channels=F1,
                kernel_size=(1, 16), # 1, 16
                stride=(1, 2), # 1, 2
                bias=False,
                groups=F1
            ),
            nn.Conv2d(
                in_channels=F1,
                out_channels=D * F1,
                kernel_size=(1, 1),
                stride=(1, 1),
                bias=False
            ),
            nn.BatchNorm2d(D * F1),
            nn.ReLU(inplace=True)
        )
        self.block_3 = nn.Sequential(
            nn.Conv2d(
                in_channels=D * F1,
                out_channels=D * F1,
                kernel_size=(3, 1),
                stride=(1, 1),
                groups=D * F1,
                bias=False
            ),
            nn.Conv2d(
                in_channels=D * F1,
                out_channels=D * D * F1,
                kernel_size=(1, 1),
                stride=(1, 1),
                groups=4,
                bias=False
            ),
            nn.BatchNorm2d(D * D * F1),
            nn.ReLU(inplace=True),
            ChannelShuffle(D * D * F1, 4),
        )
        self.block_4 = nn.Sequential(
            nn.ZeroPad2d((7, 0, 0, 0)), # 4,3 
            nn.Conv2d(
                in_channels=D * D * F1,
                out_channels=D * D * F1,
                kernel_size=(1, 8),
                stride=(1, 1),
                groups=D * D * F1,
                bias=False
            ),
            nn.BatchNorm2d(D * D * F1),
            nn.Conv2d(
                in_channels=D * D * F1,
                out_channels=D * D * D * F1,
                kernel_size=(1, 1),
                stride=(1, 1),
                groups=4,
                bias=False
            ),
            nn.BatchNorm2d(D * D * D * F1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d((1, 16)) # (1, 16)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(self.drop_out),
            nn.LazyLinear(classes_num)
        )


    def _calculate_threshold(self, loader):
        batch = next(iter(loader))

        if isinstance(batch, (list, tuple)):
            x = batch[0]
        else:
            x = batch

        x_sub = x[:4, :, :32]  # (Batch, C, 32)

        diff = torch.diff(x_sub, dim=-1)                                     
        per_channel = torch.abs(diff).mean(dim=-1)                       
        self.threshold = per_channel.max(dim=1).values.mean().item()    

        print(f"Initialized line length mean from first 4 items: {self.threshold:.6f}")

    def group_compression(self, x, G=21):
        batch_size, F, C, T = x.size()

        K = C // G

        sections = [K] * (G - 1)

        sections.append(C - sum(sections))

        group_chunks = torch.split(x, sections, dim=2)
        # 
        output_groups = []


        for chunk in group_chunks:
            'Use only two features for now'
            # x1 = chunk.mean(dim=2, keepdim=True) 
            x2 = torch.norm(chunk, p=2, dim=2, keepdim=True)
            x3 = torch.norm(chunk, p=np.inf, dim=2, keepdim=True)
            compressed_chunk = torch.cat([x2, x3], dim=2)
            output_groups.append(compressed_chunk)

        x = torch.cat(output_groups, dim=2)

        return x
    
    def forward(self, x):
        gate_mask = None
        if self.threshold is not None:
            diff        = torch.diff(x[:, :, :32], dim=-1)      
            per_channel = torch.abs(diff).mean(dim=-1)               
            score       = per_channel.max(dim=1, keepdim=True).values

            gate_mask = (score >= 14.5).float()         # I'm gonna hard code this for now          

            self.gated_count += (gate_mask == 0).sum().item()
            self.total_count += gate_mask.shape[0]

        x_proc = x.unsqueeze(1)

        if self.compress == "group" and x_proc.shape[1] > 1:
            x_proc = self.group_compression(x_proc, G=round(x_proc.shape[2] * self.ratio / 2))

        mask = torch.abs(x_proc).sum(dim=3, keepdim=True)
        mask = (mask > 0).type(torch.float)

        x_proc = self.block_1(x_proc)
        x_proc = self.block_2(x_proc)
        x_proc = x_proc * mask

        x1 = Computing_mean(x_proc, mask)
        x2 = torch.norm(x_proc, p=2, dim=2, keepdim=True)
        x3 = torch.norm(x_proc, p=np.inf, dim=2, keepdim=True)

        x_proc = torch.cat([x1, x2, x3], 2)

        x_proc = self.att(x_proc)
        x_proc = self.block_3(x_proc)
        x_proc = self.block_4(x_proc)
        
        x_proc = x_proc.view(x_proc.shape[0], -1)
        logits = self.classifier(x_proc)

        # --- 3. Final Gating for Predictions ---
        if gate_mask is not None:
            # If gate is 0, we want logits to be -inf so they don't contribute to CrossEntropy
            # (1 - 1) * -1e9 = 0
            # (1 - 0) * -1e9 = -1e9
            penalty = (1.0 - gate_mask) * -1e9
            logits = logits + penalty

        return logits