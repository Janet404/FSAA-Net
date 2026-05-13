import math
import torch
import einops
from torch import nn


class MatrixMultiplication(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a, b):
        out = a @ b
        return out


# Channel attention block (CAB)
class CAB(nn.Module):
    def __init__(self, in_channel, out_channel=None, ratio=16):
        super(CAB, self).__init__()

        self.in_channels = in_channel
        self.out_channels = out_channel
        if self.in_channels < ratio:
            ratio = self.in_channels
        self.reduced_channels = self.in_channels // ratio
        if self.out_channels == None:
            self.out_channels = in_channel

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.activation = nn.ReLU(inplace=True)
        self.fc1 = nn.Conv2d(self.in_channels, self.reduced_channels, 1, bias=False)
        self.fc2 = nn.Conv2d(self.reduced_channels, self.out_channels, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool_out = self.avg_pool(x)
        avg_out = self.fc2(self.activation(self.fc1(avg_pool_out)))

        max_pool_out = self.max_pool(x)
        max_out = self.fc2(self.activation(self.fc1(max_pool_out)))

        out = avg_out + max_out
        return self.sigmoid(out)


# Spatial attention block (SAB)
class SAB(nn.Module):
    def __init__(self, kernel_size=3):
        super(SAB, self).__init__()

        assert kernel_size in (3, 7, 11), 'kernel must be 3 or 7 or 11'
        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


# 序列连续性融合模块 (Sequence Continuity Fusion Module)
class SCFM(nn.Module):
    def __init__(
            self,
            in_channel,
            num_heads=8,
            bias=False,
            res_kernel_size=9,
    ):
        super().__init__()
        assert in_channel % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        head_dim = in_channel // num_heads
        self.scale = head_dim ** -0.5
        self.LinearExpansion = nn.Linear(in_channel, in_channel * 3, bias=bias)
        self.LinearMapping = nn.Linear(in_channel, in_channel)

        self.CrossCorrelation = MatrixMultiplication()
        self.WeightAssignment = MatrixMultiplication()

        self.dconv = nn.Conv2d(
            in_channels=self.num_heads,
            out_channels=self.num_heads,
            kernel_size=(res_kernel_size, 1),
            padding=(res_kernel_size // 2, 0),
            bias=False,
            groups=self.num_heads,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, interpolated_feat, damaged_feat):
        # Reshape
        H, W = interpolated_feat.shape[2], interpolated_feat.shape[3]
        f_int = einops.rearrange(interpolated_feat, 'B C H W -> B (H W) C')
        f_dmg = einops.rearrange(damaged_feat, 'B C H W -> B (H W) C')

        # LinearMapping
        N_I, L_I, C_I = f_int.shape
        N_D, L_D, C_D = f_dmg.shape

        # 处理插值特征分支 (Interpolated)
        Linear_int = (
            self.LinearExpansion(f_int)
            .reshape(N_I, L_I, 3, self.num_heads, C_I // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        C1_int, C2_int, W_int = Linear_int.unbind(0)

        # 处理损伤特征分支 (Damaged)
        Linear_dmg = (
            self.LinearExpansion(f_dmg)
            .reshape(N_D, L_D, 3, self.num_heads, C_D // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        C1_dmg, C2_dmg, W_dmg = Linear_dmg.unbind(0)

        # Norm & Local Feature Extraction
        C1_int = C1_int / C1_int.norm(dim=-1, keepdim=True)
        C2_int = C2_int / C2_int.norm(dim=-1, keepdim=True)
        local_int = self.dconv(W_int)

        C1_dmg = C1_dmg / C1_dmg.norm(dim=-1, keepdim=True)
        C2_dmg = C2_dmg / C2_dmg.norm(dim=-1, keepdim=True)
        local_dmg = self.dconv(W_dmg)

        # Cross-Modal Semantic Correlation (语义配齐计算)
        # 计算插值与损伤之间的相互关联矩阵
        align_matrix_ID = self.CrossCorrelation(C2_dmg.transpose(-2, -1), C1_int)
        align_matrix_DI = self.CrossCorrelation(C2_int.transpose(-2, -1), C1_dmg)

        # Adaptive Semantic Alignment Feature Map
        # 对应原代码 ACC_A
        aligned_feat_int = 0.5 * W_int + 1.0 / math.pi * self.WeightAssignment(W_int, align_matrix_ID)
        # 对应原代码 ACC_B
        aligned_feat_dmg = 0.5 * W_dmg + 1.0 / math.pi * self.WeightAssignment(W_dmg, align_matrix_DI)

        # Final Refinement for Interpolated path
        aligned_feat_int = aligned_feat_int / aligned_feat_int.norm(dim=-1, keepdim=True)
        aligned_feat_int += local_int
        aligned_feat_int = aligned_feat_int.transpose(1, 2).reshape(N_I, L_I, C_I)
        aligned_feat_int = self.LinearMapping(aligned_feat_int)

        # Final Refinement for Damaged path
        aligned_feat_dmg = aligned_feat_dmg / aligned_feat_dmg.norm(dim=-1, keepdim=True)
        aligned_feat_dmg += local_dmg
        aligned_feat_dmg = aligned_feat_dmg.transpose(1, 2).reshape(N_D, L_D, C_D)
        aligned_feat_dmg = self.LinearMapping(aligned_feat_dmg)

        # Reshape back to spatial dimensions
        f_int = einops.rearrange(f_int, 'B (H W) C -> B C H W', H=H, W=W)
        f_dmg = einops.rearrange(f_dmg, 'B (H W) C -> B C H W', H=H, W=W)
        out_int = einops.rearrange(aligned_feat_int, 'B (H W) C -> B C H W', H=H, W=W)
        out_dmg = einops.rearrange(aligned_feat_dmg, 'B (H W) C -> B C H W', H=H, W=W)

        # Final integration
        final_int = f_int + out_int
        final_dmg = f_dmg + out_dmg

        return final_int, final_dmg