import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Mlp, DropPath
#from .MFE_Cot_att import CoTAttentionAdapter as Attention
#from .S2AFormer_modules import HybridPerceptionBlock as Block
import numpy as np
from model import resnet18
from functools import partial

from model import MFE_CBAM

class Attention(nn.Module):
    def __init__(self, dim, num_patches, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.num_patches = num_patches
        self.bias = torch.ones(1, 1, self.num_patches, self.num_patches)
        self.back_bias = torch.triu(self.bias)
        self.forward_bias = torch.tril(self.bias)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):

    def __init__(
            self,
            dim,
            num_heads,
            num_patches,
            mlp_ratio=4.,
            qkv_bias=False,
            drop=0.0,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            
    ):
        super().__init__()
        self.norm1 = norm_layer(dim, elementwise_affine=True)
        self.attn = Attention(dim, num_patches, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim, elementwise_affine=True)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size[0], dtype=np.float32)
    grid_w = np.arange(grid_size[1], dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size[0], grid_size[1]])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class LayerNorm(nn.Module):
    def forward(self, x):
        return F.layer_norm(x, x.size()[1:], weight=None, bias=None, eps=1e-05)
    
#下面是旧的采用单一CTC的代码
"""
class MaskedAutoencoderViT(nn.Module):
     #Masked Autoencoder with VisionTransformer backbone
    

    def __init__(self,
                 nb_cls=80,
                 img_size=[512, 32] ,
                 patch_size=[8, 32],
                 embed_dim=1024,
                 depth=24,
                 num_heads=16,
                 mlp_ratio=4.,
                 norm_layer=nn.LayerNorm
                ):
        super().__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.layer_norm = LayerNorm()
        self.patch_embed = resnet18.ResNet18(embed_dim)
        self.grid_size = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        feature_H, feature_W = self.grid_size[1], self.grid_size[0]#获取的cnn输出的特征图尺寸，方便MFE_CBAM模块使用
        self.embed_dim = embed_dim
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim),
                                      requires_grad=False)  # fixed sin-cos embedding
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, self.num_patches,
                  mlp_ratio=mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim, elementwise_affine=True)
        self.head = torch.nn.Linear(embed_dim, nb_cls)

        self.initialize_weights()
        #添加MFE_CBAM
        self.mfe_cbam=MFE_CBAM.MFEblock(in_channels=embed_dim,atrous_rates=[2, 4, 8],H=feature_H,W=feature_W)

    def initialize_weights(self):
        # initialization
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.embed_dim, self.grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        # w = self.patch_embed.proj.weight.data
        # torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        # pos_embed = get_2d_sincos_pos_embed(self.embed_dim, [1, self.nb_query])
        # self.qry_tokens.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def generate_span_mask(self, x, mask_ratio, max_span_length):
        N, L, D = x.shape  # batch, length, dim
        mask = torch.ones(N, L, 1).to(x.device)
        span_length = int(L * mask_ratio)
        num_spans = span_length // max_span_length
        for i in range(num_spans):
            idx = torch.randint(L - max_span_length, (1,))
            mask[:,idx:idx + max_span_length,:] = 0
        return mask

    def random_masking(self, x, mask_ratio, max_span_length):
        
       # Perform per-sample random masking by per-sample shuffling.
        #Per-sample shuffling is done by argsort random noise.
       # x: [N, L, D], sequence
        
        mask = self.generate_span_mask(x, mask_ratio, max_span_length)
        x_masked = x * mask + (1 - mask) * self.mask_token
        return x_masked

    def forward(self, x, mask_ratio=0.0, max_span_length=1, use_masking=False):
        # embed patches
        x = self.layer_norm(x)
        x = self.patch_embed(x)
        #cnn完之后，过MFE_CBAM
        x=self.mfe_cbam(x)

        b, c, w, h = x.shape
        x = x.view(b, c, -1).permute(0, 2, 1)
        # masking: length -> length * mask_ratio
        if use_masking:
            x = self.random_masking(x, mask_ratio, max_span_length)
        x = x + self.pos_embed
        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        # To CTC Loss
        x = self.head(x)
        x = self.layer_norm(x)

        return x
"""



#下面是一大坨三个Class，是对CTC联合Attention解码的尝试
class HTRVisionEncoder(nn.Module):
    """
    共享的视觉编码器.
    输入: 图像 (B, C, H, W)
    输出: 特征序列 (B, T, D), T是序列长度, D是特征维度
    """
    def __init__(self, img_size=[512, 64], patch_size=[4, 64], embed_dim=768, depth=4, num_heads=6, mlp_ratio=4., norm_layer=nn.LayerNorm):
        super().__init__()
        self.embed_dim = embed_dim
        # 1. CNN特征提取器，与HTR-VT一致
        self.patch_embed = resnet18.ResNet18(embed_dim)
        
        # 2. 位置编码，与HTR-VT一致
        self.grid_size = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        feature_H, feature_W = self.grid_size[1], self.grid_size[0]#获取的cnn输出的特征图尺寸，方便MFE_CBAM模块使用
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=False)
        
        # 3. Transformer编码器，与HTR-VT一致
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation=F.gelu, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = norm_layer(embed_dim)
        self.mfe_cbam=MFE_CBAM.MFEblock(in_channels=embed_dim,atrous_rates=[2, 4, 8],H=feature_H,W=feature_W)
        
        self.initialize_weights()

    def initialize_weights(self):
        # initialization
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.embed_dim, self.grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        # w = self.patch_embed.proj.weight.data
        # torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        # pos_embed = get_2d_sincos_pos_embed(self.embed_dim, [1, self.nb_query])
        # self.qry_tokens.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        #torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)


    def forward(self, x):
        # CNN特征提取
        x = self.patch_embed(x)
        x=self.mfe_cbam(x)
        b, c, w, h = x.shape
        x = x.view(b, c, -1).permute(0, 2, 1)

        # 添加位置编码
        x = x + self.pos_embed

        # 通过Transformer编码器
        x = self.blocks(x)
        x=self.norm(x)
        return x


class AttentionDecoder(nn.Module):
    """
    标准的Attention解码器.
    输入: 目标序列 (B, L_tgt) 和 编码器输出的memory (B, T, D)
    输出: 解码后的Logits (B, L_tgt, Vocab_size)
    """
    def __init__(self, vocab_size, embed_dim=768, depth=6, num_heads=6, mlp_ratio=4.):
        super().__init__()
        # 1. 词嵌入层，将token ID转为向量
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 2. 位置编码
        self.pos_embedding = nn.Parameter(torch.zeros(1, 512, embed_dim)) # 假设最大序列长度为512

        # 3. Transformer解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation=F.gelu, batch_first=True, norm_first=True
        )
        self.decoder_blocks = nn.TransformerDecoder(decoder_layer, num_layers=depth)
        
        # 4. 输出头，将解码器输出映射到词汇表
        self.output_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, tgt, memory, tgt_mask=None, tgt_padding_mask=None):
        # 目标序列嵌入 & 添加位置编码
        tgt_emb = self.token_embedding(tgt) + self.pos_embedding[:, :tgt.size(1)]
        
        # 通过Transformer解码器 (包含自注意力和交叉注意力)
        output = self.decoder_blocks(tgt_emb, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_padding_mask)
        
        return self.output_head(output)
    
class HTRHybridModel(nn.Module):
    """
    最终的混合CTC/Attention模型.
    """
    def __init__(self, vocab_size, embed_dim=768, **kwargs):
        super().__init__()
        # 1. 实例化共享编码器
        self.encoder = HTRVisionEncoder(embed_dim=embed_dim, **kwargs)
        
        # 2. 实例化CTC解码头 (一个简单的线性层)
        self.ctc_head = nn.Linear(embed_dim, vocab_size)

        # 3. 实例化Attention解码器
        self.attention_decoder = AttentionDecoder(vocab_size=vocab_size, embed_dim=embed_dim)

    def forward(self, src_images, tgt_tokens=None, tgt_padding_mask=None):
        """
        src_images: 输入的图像批次
        tgt_tokens: 用于Attention解码器训练的目标token序列
        """
        # 1. 通过共享编码器获取特征序列 'memory'
        memory = self.encoder(src_images)
        
        # 2. CTC分支: 直接在memory上进行分类
        ctc_logits = self.ctc_head(memory)
        ctc_log_probs = F.log_softmax(ctc_logits, dim=2)

        # 3. Attention分支:
        # 在训练时，使用传入的tgt_tokens进行解码
        if tgt_tokens is not None:
            # 创建标准的上三角掩码，防止看到未来的token
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tokens.size(1)).to(src_images.device)
            attention_logits = self.attention_decoder(tgt_tokens, memory, tgt_mask=tgt_mask, tgt_padding_mask=tgt_padding_mask)
            return ctc_log_probs, attention_logits
        
        # 只有在【真正的推理】（比如用束搜索解码）且不提供目标序列时，
        # 才返回 memory 供解码器使用。
        return ctc_log_probs, memory


def create_model(nb_cls, img_size, **kwargs):
    model = HTRHybridModel(nb_cls,
                                 img_size=img_size,
                                 patch_size=(4, 64),
                                 embed_dim=768,
                                 depth=4,
                                 num_heads=6,
                                 mlp_ratio=4,
                                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                                 **kwargs)
    return model


#下面是旧的创建模型
"""
def create_model(nb_cls, img_size, **kwargs):
    model = MaskedAutoencoderViT(nb_cls,
                                 img_size=img_size,
                                 patch_size=(4, 64),
                                 embed_dim=768,
                                 depth=4,
                                 num_heads=6,
                                 mlp_ratio=4,
                                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                                 **kwargs)
    return model

"""