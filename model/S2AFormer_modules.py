# S2AFormer_modules.py

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp, DropPath

# 模块一：条带自注意力 (Strip Self-Attention, SSA)
class StripSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, sr_ratio=2, proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 空间压缩层 (Convolutional Spatial Reduction)
        self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
        self.norm = nn.LayerNorm(dim)

        # 初始的 Q, K, V 线性投射
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, dim * 2, bias=True)

        # 通道压缩层 (Channel Squeeze)，将通道维度压至 num_heads
        # 这是为了后续能方便地与 (B, h, N, 1) 的 Q/K 交互
        self.channel_squeeze_q = nn.Linear(dim, num_heads)
        self.channel_squeeze_k = nn.Linear(dim, num_heads)

        # 最终的输出投影
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, H, W):
        B, N, C = x.shape
        
        # 1. 生成全分辨率的 Query
        q = self.q(x) # (B, N, C)

        # 2. 空间压缩，并生成低分辨率的 Key 和 Value
        x_kv = x.transpose(1, 2).reshape(B, C, H, W)
        x_kv = self.sr(x_kv) # (B, C, H/sr, W/sr)
        x_kv = x_kv.reshape(B, C, -1).transpose(1, 2) # (B, N_s, C)
        x_kv = self.norm(x_kv)
        
        kv = self.kv(x_kv).reshape(B, -1, 2, C).permute(2, 0, 1, 3) # (2, B, N_s, C)
        k, v = kv[0], kv[1] # k:(B, N_s, C), v:(B, N_s, C)
        
        # 3. 通道压缩，得到“条带”状的 Q 和 K
        q_squeeze = self.channel_squeeze_q(q).reshape(B, N, self.num_heads, 1).permute(0, 2, 1, 3) # (B, h, N, 1)
        k_squeeze = self.channel_squeeze_k(k).reshape(B, -1, self.num_heads, 1).permute(0, 2, 1, 3) # (B, h, N_s, 1)
        
        # 4. 高效的注意力计算
        attn = (q_squeeze @ k_squeeze.transpose(-2, -1)) * self.scale # (B, h, N, N_s)
        attn = attn.softmax(dim=-1)

        # 5. 信息聚合
        # 将 v 拆分到多头
        v = v.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (B, h, N_s, C_head)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        # 6. 最终输出
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x

# 模块二：局部交互模块 (Local Interaction Module, LIM)
class LocalInteractionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 论文中LIM由深度可分离卷积和分组卷积构成，这里简化为一个高效的瓶颈结构
        self.conv1 = nn.Conv2d(dim, dim // 2, kernel_size=1)
        self.dwconv = nn.Conv2d(dim // 2, dim // 2, kernel_size=3, padding=1, groups=dim // 2) # Depth-wise
        self.conv2 = nn.Conv2d(dim // 2, dim, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.conv1(x)
        x = self.act(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.conv2(x)
        x = x.reshape(B, C, N).transpose(1, 2)
        return x

# 模块三：混合感知模块 (Hybrid Perception Block, HPB) - 这是对外暴露的最终模块
class HybridPerceptionBlock(nn.Module):
    def __init__(self, dim, num_heads, num_patches, grid_size, mlp_ratio=4., proj_drop=0., drop_path=0., norm_layer=nn.LayerNorm, sr_ratio=2, **kwargs):
        super().__init__()
        self.grid_size = grid_size
        
        # 根据论文图3(c)的结构来构建
        # 注意力部分
        self.norm1 = norm_layer(dim)
        self.attn = StripSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio, proj_drop=proj_drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # 局部交互部分
        self.norm2 = norm_layer(dim)
        self.lim = LocalInteractionModule(dim)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # MLP部分
        self.norm3 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=proj_drop)
        self.drop_path3 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        H, W = self.grid_size
        
        # 论文中的公式 f_ssa = SSA(LN(x)) + x (这里的x是经过第一层卷积的)
        # 我们的Block输入就是x，所以直接用x
        # 1. SSA分支
        x = x + self.drop_path1(self.attn(self.norm1(x), H, W))
        
        # 2. LIM分支
        x = x + self.drop_path2(self.lim(self.norm2(x), H, W))

        # 3. MLP分支
        x = x + self.drop_path3(self.mlp(self.norm3(x)))
        
        return x