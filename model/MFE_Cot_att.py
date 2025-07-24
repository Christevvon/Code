# MFE_Cot_att.py (最终版本)

import torch
from torch import nn
from torch.nn import functional as F

# 内部模块1：用于生成k1的多尺度膨胀卷积模块
class MultiScaleKeyEmbed(nn.Module):
    def __init__(self, dim, kernel_size=3, atrous_rates=[1, 3, 6], num_groups=32):
        super().__init__()
        self.atrous_rates = atrous_rates
        
        self.branches = nn.ModuleList()
        for rate in atrous_rates:
            padding = rate # 对于3x3卷积核，padding=dilation_rate即可保持尺寸不变
            self.branches.append(nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, dilation=rate, groups=4, bias=False),
                nn.GroupNorm(num_groups, dim),
                nn.ReLU()
            ))
        
        self.conv_1x1 = nn.Conv2d(dim * len(atrous_rates), dim, 1, bias=False)
        self.norm = nn.GroupNorm(num_groups, dim)
        self.act = nn.ReLU()

    def forward(self, x):
        branch_outputs = [branch(x) for branch in self.branches]
        x_concat = torch.cat(branch_outputs, dim=1)
        x_fused = self.conv_1x1(x_concat)
        x_fused = self.act(self.norm(x_fused))
        return x_fused

# 内部模块2：CoTAttention的核心逻辑实现
class CoTAttention(nn.Module):
    def __init__(self, dim=512, kernel_size=3, atrous_rates=[1, 3, 6], num_groups=32):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        
        self.key_embed = MultiScaleKeyEmbed(dim, kernel_size, atrous_rates, num_groups=num_groups)
        
        self.value_embed = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GroupNorm(num_groups, dim)
        )

        factor = 4
        att_inter_channels = 2 * dim // factor
        att_num_groups = num_groups
        while att_inter_channels % att_num_groups != 0:
            att_num_groups //= 2

        self.attention_embed = nn.Sequential(
            nn.Conv2d(2*dim, att_inter_channels, 1, bias=False),
            nn.GroupNorm(att_num_groups, att_inter_channels),
            nn.ReLU(),
            nn.Conv2d(att_inter_channels, kernel_size*kernel_size*dim, 1)
        )

        # 增加可学习的融合权重, 初始化为alpha=0, beta=1，让模型从更简单的k2路径开始学习
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x):
        bs, c, h, w = x.shape
        k1 = self.key_embed(x)
        v = self.value_embed(x).view(bs, c, -1)
        y = torch.cat([k1, x], dim=1)
        att = self.attention_embed(y)
        att = att.reshape(bs, c, self.kernel_size*self.kernel_size, h, w)
        att = att.mean(2, keepdim=False).view(bs, c, -1)
        k2 = F.softmax(att, dim=-1) * v
        k2 = k2.view(bs, c, h, w)
        
        # 使用可学习的权重进行融合
        return self.alpha * k1 + self.beta * k2

# ====================================================================================
#  对外暴露的“即插即用”适配器模块 (您唯一需要从这个文件导入的类)
# ====================================================================================
class CoTAttentionAdapter(nn.Module):
    def __init__(self, dim, num_patches, grid_size, num_heads=None, proj_drop=0., norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        
        if grid_size is None:
            raise ValueError("CoTAttentionAdapter requires a 'grid_size' argument [H, W].")
        self.H, self.W = grid_size
        
        if self.H * self.W != num_patches:
            raise ValueError(f"grid_size H*W ({self.H}*{self.W}={self.H*self.W}) does not match num_patches ({num_patches}).")
         # 1. 定义我们底层的CoTAttention能接受的特定参数列表
        cot_attn_keys = ['kernel_size', 'atrous_rates', 'num_groups']

        # 2. 从kwargs中只筛选出这些特定参数，构建一个新的字典
        cot_attn_kwargs = {key: kwargs[key] for key in cot_attn_keys if key in kwargs}

        # 3. 只将筛选后的参数传递给CoTAttention
        self.attn = CoTAttention(dim=dim, **cot_attn_kwargs)
        # 内部实例化真正的CoTAttention模块，并传递参数
        #self.attn = CoTAttention(dim=dim, **kwargs)
        
        # 增加两个LayerNorm层作为“数据尺度稳定器”
        self.norm_in = norm_layer(dim)
        self.norm_out = norm_layer(dim)
        
        # 最后的线性投影层
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        
        # 0. 输入前进行LayerNorm
        x_normed = self.norm_in(x)
        
        # 1. 从序列 (B, N, C) 变回特征图 (B, C, H, W)
        x_2d = x_normed.transpose(1, 2).reshape(B, C, self.H, self.W)
        
        # 2. 应用CoTAttention核心模块
        x_2d_out = self.attn(x_2d)
        
        # 3. 从特征图 (B, C, H, W) 变回序列 (B, N, C)
        x_out_seq = x_2d_out.reshape(B, C, N).transpose(1, 2)
        
        # 4. 模块输出后再次进行LayerNorm
        x_out_normed = self.norm_out(x_out_seq)
        
        # 5. 应用投影层，完成最终输出
        x_out_proj = self.proj(x_out_normed)
        x_out_proj = self.proj_drop(x_out_proj)
        
        return x_out_proj