# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
import torch.distributed as dist
# from einops import rearrange
import torch.nn.functional as F
import xformers.ops
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"# 解决huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import AutoConfig
from accelerate import Accelerator
from torch.distributed import init_process_group
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
  
#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


# class LabelEmbedder(nn.Module):
#     """
#     Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
#     """
#     def __init__(self, num_classes, hidden_size, dropout_prob):
#         super().__init__()
#         use_cfg_embedding = dropout_prob > 0
#         self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
#         self.num_classes = num_classes
#         self.dropout_prob = dropout_prob

#     def token_drop(self, labels, force_drop_ids=None):
#         """
#         Drops labels to enable classifier-free guidance.
#         """
#         if force_drop_ids is None:
#             drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
#             print("force_drop_ids", force_drop_ids)
        
#         else:
#             drop_ids = force_drop_ids == 1
#             print("force_drop_ids1", force_drop_ids)
#         print("drop_ids", drop_ids,self.num_classes,labels.shape)
#         labels = torch.where(drop_ids, self.num_classes, labels)
#         return labels

#     def forward(self, labels, train, force_drop_ids=None):
#         use_dropout = self.dropout_prob > 0
#         if (train and use_dropout) or (force_drop_ids is not None):
#             labels = self.token_drop(labels, force_drop_ids)
#         # print("labels:", labels.shape)
#         embeddings = self.embedding_table(labels)
#         # print("embeddings:", embeddings.shape)
#         return embeddings


#################################################################################
#                                 Core DiT Model                                #
#################################################################################
     
# class MaskedMLP(nn.Module):
#     def __init__(self, hidden_size, mlp_ratio, N_max):
#         super().__init__()
#         mlp_hidden_dim = int(hidden_size * mlp_ratio)
#         approx_gelu = lambda: nn.GELU(approximate="tanh")
#         self.N_max = N_max
#         # 初始化Mlp，假设in_features = N_max * hidden_size
#         self.mlp = Mlp(in_features=N_max * hidden_size, hidden_features=mlp_hidden_dim, out_features=hidden_size, act_layer=approx_gelu, drop=0)

#     def forward(self, x, mask=None):
#         B, N, D = x.shape
#         # 如果有 mask，则 mask 用于跳过填充部分
#         if mask is not None:
#             x = x * mask.unsqueeze(-1)  # 将填充部分置为0
        
#         if N < self.N_max:
#             padding = torch.zeros(B, self.N_max - N, D).to(x.device)
#             x = torch.cat([x, padding], dim=1)
        
#         x_flattened = x.view(B, -1)
#         # 通过 MLP 转换，输出为 [B, D]
#         x_out = self.mlp(x_flattened)
        
#         return x_out
               
####################################Attention for img & LLMfeature######################################
# input:
# x:img after va
# LLMfeature:utput of LLM

# what to do?
# let x and LLMfeature be Q1 & Q2,then we get attention map A1 & A2
# concat/norm/... A1 and A2

# output:
# final result

# class MutualAttentionFusion(nn.Module):
#     """
#     利用互相交叉注意力对 LLMfeature 和 x 进行融合：
#     - 以 LLMfeature（单 token）为 query 对 x 进行 attention 得到 Q1；
#     - 以 x 为 query 对 LLMfeature（单 token）进行 attention 得到 Q2；
#     - 将 Q1 扩展到与 Q2 相同长度后 concat，再通过线性层融合到 hidden_size。
#     """
#     def __init__(self, hidden_size, num_heads, dropout_rate = 0.1):
#         super().__init__()
#         self.hidden_size = hidden_size
#         # 定义两个多头注意力模块
#         self.attn_llm2x = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
#         self.attn_x2llm = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
        
#         #层归一 + dropout 
#         self.concat_norm = nn.LayerNorm(2 * hidden_size)
#         self.dropout = nn.Dropout(dropout_rate)

#         # 融合后的线性映射层：将拼接后的2*hidden_size映射回hidden_size
#         self.fusion_linear = nn.Linear(2 * hidden_size, hidden_size)
        
#     def forward(self, x, llm_feature):
#         """
#         x: [B, T, hidden_size] —— 图像特征
#         llm_feature: [B, hidden_size] —— LLM特征，已经经过线性投影（例如easycombine）
#         """
#         B, T, H = x.shape
        
#         # 先将 llm_feature扩展为 [B, 1, hidden_size]
#         llm_feature = llm_feature.unsqueeze(1)  # [B, 1, hidden_size]
        
#         # 第一条路径：以 llm_feature 作为 query，x 作为 key, value，得到 Q1, 输出 shape [B, 1, hidden_size]
#         # 注意 nn.MultiheadAttention 参数设置 batch_first=True, 输入为 [B, seq_len, hidden_size]
#         Q1, _ = self.attn_llm2x(query=llm_feature, key=x, value=x)
        
#         # 第二条路径：以 x 作为 query，llm_feature 作为 key, value
#         # 因为 llm_feature只有1个token，可以直接使用
#         Q2, _ = self.attn_x2llm(query=x, key=llm_feature, value=llm_feature)
#         # Q2 shape: [B, T, hidden_size]
        
#         # 将 Q1 扩展到 [B, T, hidden_size]
#         Q1_expanded = Q1.expand(-1, T, -1)
        
#         # 将两者在最后一维拼接，得到 [B, T, 2 * hidden_size]
#         combined = torch.cat([Q1_expanded, Q2], dim=-1)
        
#         combined = self.concat_norm(combined)  # [B, T, 2 * hidden_size]
#         combined = self.dropout(combined)  # [B, T, 2 * hidden_size]
#         # 通过一个线性层映射回 hidden_size
#         fused_feature = self.fusion_linear(combined)  # [B, T, hidden_size]
        
#         return fused_feature
class MutualAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1, kv_dim=None):
        """
        轻量级单向融合层 (Gated Unidirectional Cross-Attention)
        修复版：支持 2D 输入自动升维
        """
        super().__init__()
        
        self.dim = dim
        self.kv_dim = kv_dim if kv_dim is not None else dim
        
        # 1. 归一化层
        self.norm_x = nn.LayerNorm(dim)
        self.norm_llm = nn.LayerNorm(self.kv_dim)
        
        # 2. 单向 Cross Attention
        # batch_first=True 要求输入为 [Batch, Seq, Dim]
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True,
            kdim=self.kv_dim,
            vdim=self.kv_dim
        )
        
        # 3. 内部门控 (Learnable Gate), 初始化为 0
        # self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, llm_feature):
        """
        x: [Batch, N, Dim] - AD visual feature
        llm_feature: [Batch, KV_Dim] (2D) 或 [Batch, M, KV_Dim] (3D)
        """
        # --- 关键修复：处理 2D 输入 ---
        # 如果 llm_feature 是 [Batch, Dim]，强行变成 [Batch, 1, Dim]
        if llm_feature.dim() == 2:
            llm_feature = llm_feature.unsqueeze(1)
            
        # 1. Pre-Norm
        x_norm = self.norm_x(x)
        llm_norm = self.norm_llm(llm_feature)
        
        # 2. Cross Attention 计算
        # query=x (序列长度 N), key/value=llm (序列长度 M 或 1)
        # 自动广播机制会处理 [Batch, 1, Dim] 的情况
        attn_out, _ = self.cross_attn(query=x_norm, key=llm_norm, value=llm_norm)
        
        # 3. 门控残差连接
        # out = x + self.gate * attn_out
        
        return attn_out #out
########################################################################################################
# class DiTBlock(nn.Module):#在这里设计“生成prompt”和图像特征的cross-attention！！！！！！！！！！！！！！！！！！！！
#     """
#     A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
#     """
#     def __init__(self, input_size, hidden_size, num_heads, mlp_ratio=4.0, dropout_rate=0.1, **block_kwargs):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
#         self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
#         self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
#         mlp_hidden_dim = int(hidden_size * mlp_ratio)
#         approx_gelu = lambda: nn.GELU(approximate="tanh")
#         self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
#         self.adaLN_modulation = nn.Sequential(
#             nn.SiLU(),
#             nn.Linear(hidden_size, 6 * hidden_size, bias=True)
#         )
#         # TODO部分：定义一个简单的融合层，将 LLMfeature 投影到 hidden_size 维度
#         # self.easycombine = nn.Linear(4096, hidden_size)#LLMfeature的维度为4096
#         self.easycombine = nn.Sequential(
#             nn.LayerNorm(4096),  # 先归一化一下高维特征
#             nn.Linear(4096, 2048),  # 压到中间小一点
#             nn.GELU(),              # 激活
#             nn.Linear(2048, hidden_size),  # 最后压成 hidden_size
#         )

#         # 新增：互相交叉注意力融合模块
#         self.mutual_fusion = MutualAttentionFusion(hidden_size, num_heads)
#         # 拼接后的融合：先对 [B, T, 2*hidden_size] 进行 LayerNorm 和 Dropout
#         # self.concat_norm = nn.LayerNorm(2 * hidden_size)
#         # self.dropout = nn.Dropout(dropout_rate)
#         # 将归一化后的特征与投影后的 LLM 特征拼接后，通过一个线性层投影回 hidden_size
#         # self.final_proj = nn.Linear(3 * hidden_size, hidden_size)
#         # self.act = nn.GELU()
#         # 可学习向量化门控，每个通道（hidden_size）都需要单独学习
#         # self.gate = nn.Parameter(torch.zeros(hidden_size))  # [hidden_size]
#         # 可学习标量参数
#         self.alpha = nn.Parameter(torch.tensor(0.5))
#         self.beta = nn.Parameter(torch.tensor(1.0))
#         # —— 新增：segm条件 Cross-Attn —— #
#          # 注意这里用另一个 layernorm，保持和自注意力分开
#         self.norm_cond = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
#         self.cond_attn = nn.MultiheadAttention(hidden_size, num_heads,batch_first=True)
        
#         self.norm4fusion = nn.LayerNorm(hidden_size)


        
    # def forward(self, x, c,prefeature,cond_tokens):
    #     shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
    #     x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
    #     ########################### MoE feature ############################################
    #     x_cond = self.norm_cond(x)
    #     x_attn, _ = self.cond_attn(query=x_cond, key=cond_tokens, value=cond_tokens)
    #     x = x + x_attn  # 残差加回
    #     # 经过激活层和最终线性层投影回 [B, T, hidden_size]
    #     # output_feature = self.act(self.final_proj(fused_feature))  # [B, T, hidden_size]
    #     # print("x.shape of DiT Block:", x.shape)
        
    #     x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))#考虑上下两句代码交换？
    #     ############################# LLM feature ############################################
    #     # x = self.alpha * fused_feature + self.beta * x  # 加权融合
    #     # 将LLMfeature投影到hidden_size维度
    #     prefeature = prefeature.to(torch.float32)
    #     proj_llm = self.easycombine(prefeature)  # [B, hidden_size]
    #     # 利用 MutualAttentionFusion 进行交叉注意力融合
    #     # 注意：x形状 [B, T, hidden_size]，proj_llm 形状 [B, hidden_size]
    #     fused_feature = self.mutual_fusion(x, proj_llm)  # [B, T, hidden_size]
    #     fused_feature = self.norm4fusion(fused_feature) # 新加一个LayerNorm
    #     x = self.beta * x + self.alpha * fused_feature  # 残差连接
    #     # x = self.alpha * fused_feature
    #     # 无双向attention融合
    #     # proj_llm_expanded = proj_llm.unsqueeze(1)
    #     # x = x + proj_llm_expanded
    #     return x # fused_feature
class DiTBlock(nn.Module):
    def __init__(self, input_size, hidden_size, num_heads, mlp_ratio=4.0, dropout_rate=0.1, **block_kwargs):
        super().__init__()
        # 1. 标准 DiT 组件
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

        # # 2. LLM 特征映射 (建议：如果在Block外做一次映射更省显存，但这里保留也行)
        # self.easycombine = nn.Sequential(
        #     nn.LayerNorm(4096),
        #     nn.Linear(4096, 2048),
        #     nn.GELU(),
        #     nn.Linear(2048, hidden_size),
        # )

        # 3. 融合模块
        self.mutual_fusion = MutualAttentionFusion(hidden_size, num_heads)
        
        # 4. MoE Cross-Attention
        self.norm_cond = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cond_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        
        # 【关键优化】定义可学习的零初始门控 (Zero-Init Gates)
        # 替代原本的 alpha/beta
        self.gate_llm = nn.Parameter(torch.zeros(1)) 
        self.gate_moe = nn.Parameter(torch.zeros(1)) # torch.tensor(0.5)

    def forward(self, x, c, proj_llm, cond_tokens):
        # c: timestep embedding
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        # -------------------------------------------------
        # Step 1: Self-Attention (Image Internal Global)
        # -------------------------------------------------
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        
        # -------------------------------------------------
        # Step 2: Ingest External Conditions (MoE & LLM)
        # -------------------------------------------------
        # 这里统一放在 MLP 之前，让 MLP 能消化这些信息
        
        # (A) MoE / Segmentation Feature Injection
        # 使用单独的 Norm 或复用 norm1 (通常用单独的)
        x_cond = self.norm_cond(x) 
        # 这里 cond_tokens 包含了 seg 和 bag
        x_attn_moe, _ = self.cond_attn(query=x_cond, key=cond_tokens, value=cond_tokens)
        x = x + self.gate_moe * x_attn_moe  # 使用零初始化的门控
        
        # (B) LLM Feature Injection
        # 类型转换建议放在 Block 外面做一次即可，但这里写也无妨
        # prefeature = prefeature.to(x.dtype) 
        # proj_llm = self.easycombine(prefeature) # [B, H]
        
        # 双向融合
        fused_delta = self.mutual_fusion(x, proj_llm)
        x = x + self.gate_llm * fused_delta # 使用零初始化的门控
        
        # -------------------------------------------------
        # Step 3: MLP (Processing & Integration)
        # -------------------------------------------------
        # MLP 现在能看到 x 自身、MoE 的信息 以及 LLM 的指令
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        
        return x

################################################################################
class CrossAttentionExpert(nn.Module):
    def __init__(self, dim_in, dim_out, text_dim):
        super().__init__()
        self.seg_proj = nn.Conv2d(dim_in, dim_in, 3, padding=1)
        self.norm = nn.LayerNorm(dim_in)
        
        self.q_proj = nn.Linear(dim_in, dim_in)
        self.k_proj = nn.Linear(text_dim, dim_in)
        self.v_proj = nn.Linear(text_dim, dim_in)
        self.out_proj = nn.Linear(dim_in, dim_out)

    def forward(self, seg_feat, text_feat):  # seg: [B, C, H, W], text_feat: [B, L, D_text]
        B, C, H, W = seg_feat.shape

        seg_flat = seg_feat.flatten(2).transpose(1, 2)  # [B, HW, C]
        seg_norm = self.norm(seg_flat)
        Q = self.q_proj(seg_norm)  # [B, HW, C]
        K = self.k_proj(text_feat)  # [B, L, C]
        V = self.v_proj(text_feat)  # [B, L, C]

        attn = torch.matmul(Q, K.transpose(-2, -1)) / (C ** 0.5)  # [B, HW, L]
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, V)  # [B, HW, C]
        out = self.out_proj(out)  # [B, HW, C_out]
        out = out.transpose(1, 2).reshape(B, -1, H, W)  # [B, C_out, H, W]

        return out,attn.detach()  # 返回注意力权重用于可视化


class SegLatentProcessor(nn.Module):
    """
    输入：来自 VAE 的 latent 特征 [B, C_latent, H, W]
    输出：处理后的特征 [B, C_seg, H, W]
    """
    def __init__(self, in_channels: int = 4, out_channels: int = 1152):# 1152hidden size
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.proj(x)

class GraphReasoner(nn.Module):
    """
    [模块 1: Global Reasoner] 
    负责从专家图谱中提取全局结构向量 struct_vec
    """
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        self.gcn = nn.Linear(hidden_dim, hidden_dim)
        self.readout_attn = nn.Linear(hidden_dim, 1)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, expert_feats, adj_matrix):
        # expert_feats: [B, N, C]
        # adj_matrix:   [B, N, N]
        h = self.node_mlp(expert_feats)
        
        # Row-Normalize
        degree = adj_matrix.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        adj_norm = adj_matrix / degree
        
        # GCN
        h_graph = torch.bmm(adj_norm, h)
        h_graph = F.relu(self.gcn(h_graph))
        
        # Readout
        attn_scores = F.softmax(self.readout_attn(h_graph), dim=1)
        global_feat = (h_graph * attn_scores).sum(dim=1)
        
        return self.out_proj(global_feat)


class MoEConditionFuser(nn.Module):
    def __init__(self, seg_channels, text_dim, hidden_dim=128, out_dim=64, num_experts=10, t_embed_dim=128):
        super().__init__()
        self.seg_channels = seg_channels
        self.num_experts = num_experts
        self.out_dim = out_dim 
        self.hidden_dim = hidden_dim

        # 1. Projections
        self.seg_proj = nn.Conv2d(seg_channels, hidden_dim, 1)
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        # 2. Experts
        self.experts = nn.ModuleList([
            CrossAttentionExpert(hidden_dim, out_dim, text_dim) for _ in range(num_experts)
        ])

        # 3. Gating
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1)
        )
        
        # 4. [模块 2: Interaction Assist] 
        # 用于在专家交互后，对特征进行平滑和变换，方便残差连接
        self.gcn_assist = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, 1),
            nn.GroupNorm(4, out_dim), # GroupNorm 适合这种 batch 较小的中间特征
            nn.ReLU()
        )

        # 5. [模块 1: Reasoner]
        self.graph_reasoner = GraphReasoner(
            in_dim=out_dim, 
            hidden_dim=hidden_dim, 
            out_dim=hidden_dim
        )

    def forward(self, seg_feat: torch.Tensor, text_feat: torch.Tensor):
        B, C, H, W = seg_feat.shape
        
        # --- Pre-computation ---
        seg_encoded = self.seg_proj(seg_feat)
        text_global = text_feat.mean(dim=1)
        text_encoded = self.text_proj(text_global)

        # --- Gating ---
        seg_global = F.adaptive_avg_pool2d(seg_encoded, 1).flatten(1)
        fuse_vec = torch.cat([seg_global, text_encoded], dim=1)
        gate_weights = self.gate_net(fuse_vec) # [B, N]
        
        # --- Experts Run ---
        expert_outputs = []
        expert_attns = []
        for expert in self.experts:
            out, attn = expert(seg_encoded, text_feat)
            expert_outputs.append(out)
            expert_attns.append(attn)

        E_out = torch.stack(expert_outputs, dim=1) # [B, N, C_out, H, W]
        E_attn = torch.stack(expert_attns, dim=1)  # [B, N, HW, L]

        # =========================================================
        # 核心部分：Graph Construction (构建图)
        # =========================================================
        
        # 计算邻接矩阵
        spatial_attn = E_attn.mean(dim=-1) # [B, N, HW]
        spatial_attn_norm = F.normalize(spatial_attn, p=2, dim=-1)
        # [B, N, HW] @ [B, HW, N] -> [B, N, N]
        adj_matrix = torch.bmm(spatial_attn_norm, spatial_attn_norm.transpose(1, 2))

        # =========================================================
        # 分支 A: Graph Interaction (专家互相交流，优化特征)
        # =========================================================
        
        # 这里的逻辑是：如果 Adj[i][j] 很大，说明专家 i 和 j 关注同一区域，
        # 那么专家 i 就会融合一部分专家 j 的特征。
        
        # Einstein Summation: 
        # b:batch, i:target_expert, j:source_expert, c:channel, h:height, w:width
        graph_enhanced_feat = torch.einsum('bij, bjchw -> bichw', adj_matrix, E_out)
        
        # 将交互后的特征进行变换，准备残差连接
        # reshape 为 [B*N, C, H, W] 进行 2D 卷积处理
        enhanced_flat = graph_enhanced_feat.contiguous().view(B * self.num_experts, self.out_dim, H, W)
        enhanced_processed = self.gcn_assist(enhanced_flat)
        # 还原形状
        enhanced_processed = enhanced_processed.view(B, self.num_experts, self.out_dim, H, W)
        
        # 残差连接：原始特征 + 交互修正
        E_out_final = E_out + enhanced_processed

        # =========================================================
        # 分支 B: Graph Reasoning (提取全局结构向量)
        # =========================================================
        
        # 准备节点特征：使用"交互后"的特征均值，还是"原始"特征均值？
        # 建议：使用原始特征 E_out 的均值，或者 E_out_final 的均值皆可。
        # 这里使用 E_out_final，因为它是更完善的信息。
        node_feats = E_out_final.mean(dim=[-2, -1]) # [B, N, C_out]
        
        # 提取 struct_vec
        struct_vec = self.graph_reasoner(node_feats, adj_matrix) # [B, hidden]

        # =========================================================
        # 最终输出融合
        # =========================================================

        # 1. 像素级特征融合 (使用经过交互优化的 E_out_final)
        gate_weights_reshaped = gate_weights.view(B, self.num_experts, 1, 1, 1)

        fused = (gate_weights_reshaped * E_out_final).sum(dim=1) # [B, C_out, H, W]

        # 返回完整全家桶
        return fused, struct_vec, gate_weights.detach(), E_attn.detach(), adj_matrix.detach()


# class MoEConditionFuser(nn.Module):
#     def __init__(self, seg_channels, text_dim, hidden_dim=128, out_dim=64, num_experts=6,t_embed_dim = 128):# t_embed_dim?
#         super().__init__()
#         self.seg_channels = seg_channels
#         self.text_dim = text_dim
#         self.t_embed_dim = t_embed_dim
#         self.hidden_dim = hidden_dim
#         self.out_dim = out_dim
#         self.num_experts = num_experts

#         # Projection for seg feature
#         self.seg_proj = nn.Conv2d(seg_channels, hidden_dim, 1)

#         # Projection for text feature (assumed pooled or attended)
#         self.text_proj = nn.Linear(text_dim, hidden_dim)

#         # Expert networks (e.g., MLP per expert)
#         # self.experts = nn.ModuleList([
#         #     nn.Sequential(
#         #         nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
#         #         nn.ReLU(),
#         #         nn.Conv2d(hidden_dim, out_dim, 3, padding=1)
#         #     ) for _ in range(num_experts)
#         # ])
#         self.experts = nn.ModuleList([
#             CrossAttentionExpert(hidden_dim, out_dim, text_dim) for _ in range(num_experts)
#         ])

#         # Gating network：text + seg global pooled -> weight over experts
#         self.gate_net = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim), # NEW: 增加 gate_net 输入层的维度，以容纳 t_emb
#             nn.ReLU(),
#             nn.Linear(hidden_dim, num_experts),
#             nn.Softmax(dim=-1)
#         )

#     def forward(self, seg_feat: torch.Tensor, text_feat: torch.Tensor,t_emb: torch.Tensor):
#         B, C, H, W = seg_feat.shape
#         seg_encoded = self.seg_proj(seg_feat)  # [B, H', W', D]

#         # Text pooling (可改成 Cross-Attn 得到更细粒度特征)
#         text_global = text_feat.mean(dim=1)  # [B, D_text]
#         text_encoded = self.text_proj(text_global)  # [B, D]

#         # Gating
#         seg_global = F.adaptive_avg_pool2d(seg_encoded, 1).squeeze(-1).squeeze(-1)  # [B, D]
#         fuse_vec = torch.cat([seg_global, text_encoded], dim=1)  # [B, 2D]

#         # NEW: 将 t_emb 拼接到 fuse_vec 中
#         # fuse_vec_with_time = torch.cat([fuse_vec, t_emb], dim=1) # <--- 核心修改在这里

#         gate_weights = self.gate_net(fuse_vec)  # [B, N_expert]
#         # 使用带有时间信息的向量来计算门控权重
#         # gate_weights = self.gate_net(fuse_vec_with_time)

#         # visualize gate weights
#         visualize_gate_weights = gate_weights.detach()
        
#         # Expert fusion
#         # expert_outputs = torch.stack([expert(seg_encoded) for expert in self.experts], dim=1)  # [B, N, C_out, H, W]
#     #    expert_outputs = torch.stack([expert(seg_encoded,text_feat) for expert in self.experts], dim=1)  # [B, N, C_out, H, W]

#         # visualize expert outputs######################################################
#         # 收集每个专家的输出和注意力图
#         expert_outputs = []
#         expert_attns = []
#         for expert in self.experts:
#             output, attn = expert(seg_encoded, text_feat)
#             expert_outputs.append(output)
#             expert_attns.append(attn)

#         expert_outputs = torch.stack(expert_outputs, dim=1)  # [B, N_expert, C_out, H, W]
#         expert_attns = torch.stack(expert_attns, dim=1)      # [B, N_expert, HW, L]
#         ###############################################################################
#         gate_weights = gate_weights.view(B, self.num_experts, 1, 1, 1)
#         fused = (gate_weights * expert_outputs).sum(dim=1)  # [B, C_out, H, W]

#         return fused,visualize_gate_weights,expert_attns.detach()  # 给 DiT 使用的条件图

################################################################################

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

####################################we need to combine img feature and text feature,then we will put it into LLM################################## 
# class FusionMLP(nn.Module):#图像特征和appear_outputs的融合层 
#     def __init__(self, x_dim, text_dim, hidden_dim=4096):
#         super(FusionMLP, self).__init__()
#         self.fc1 = nn.Linear(x_dim + text_dim, hidden_dim)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.device = torch.cuda.current_device()
#     def forward(self, x, text_feat):
#         B, C, H, W = x.shape
#         B, T, D = text_feat.shape
#         # 将图像特征展平
#         x_flat = x.view(B, -1)  # 形状变为 [B, C*H*W]
#         # 将文本特征展平
#         text_feat_flat = text_feat.view(B, -1)  # 形状变为 [B, T*D]
#         # 拼接图像特征和文本特征
#         combined = torch.cat([x_flat, text_feat_flat], dim=-1)  # 拼接后的形状为 [B, C*H*W + T*D]
#         combined = combined.to(self.fc1.weight.device)
#         # x: [B, x_dim], text_feat: [B, text_dim]
#         # combined = torch.cat([x, text_feat], dim=-1)  # 拼接两个特征
#         out = self.fc1(combined)
#         out = self.relu(out)
#         out = self.fc2(out)  # 输出 [B, 4096]
#         return out

# class FusionMLPWithAttention(nn.Module):
#     def __init__(self, x_dim, text_dim, hidden_dim=4096, num_heads=8):
#         super(FusionMLPWithAttention, self).__init__()

#         # Multihead Attention层，用于将x和text_appear_feat融合
#         self.attention = nn.MultiheadAttention(embed_dim=x_dim, num_heads=num_heads)

#         # 线性层将文本特征映射到与图像特征相同的维度
#         self.text_proj = nn.Linear(text_dim, x_dim)  # [B, T, text_dim] -> [B, T, x_dim]

#         # MLP结构
#         self.fc1 = nn.Linear(x_dim, hidden_dim)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.fc3 = nn.Linear(hidden_dim, 4096)  # 输出的目标维度是 [B, 4096]

#     def forward(self, x, text_appear_feat):
#         """
#         x: 图像特征经过VAE编码后的输出 [B, C, H, W]
#         text_appear_feat: 文本特征经过T5编码后的输出 [B, T, text_dim]
#         """
#         B, C, H, W = x.shape  # [B, C, H, W]
#         B_text, T, text_dim = text_appear_feat.shape  # [B, T, text_dim]

#         # 1. 将图像特征展平为 [B, C*H*W]
#         x_flat = x.view(B, C * H * W)  # [B, C*H*W]
        
#         # 2. 将文本特征通过线性层映射到与图像特征相同的维度
#         text_feat_proj = self.text_proj(text_appear_feat)  # [B, T, text_dim] -> [B, T, x_dim]
        
#         # 3. 调整文本特征的维度顺序，使其符合Attention的输入要求
#         text_feat_flat = text_feat_proj.permute(1, 0, 2)  # [T, B, x_dim]
        
#         # 4. 使用自注意力机制将图像特征和文本特征进行融合
#         attn_output, _ = self.attention(x_flat.unsqueeze(0), text_feat_flat, text_feat_flat)  # [seq_len, B, x_dim]
        
#         # 5. 使用MLP进行进一步处理
#         out = self.fc1(attn_output.squeeze(0))  # [B, x_dim] -> [B, hidden_dim]
#         out = self.relu(out)
#         out = self.fc2(out)  # [B, hidden_dim]
#         out = self.fc3(out)  # [B, 4096]

#         return out

##########################################################################################################################################################

class DiT(nn.Module):#设计图像特征和appear_outputs的融合层或函数，添加冻结的LLM层，前两者融合后输入到LLM里面再输入到DiTblock
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,# default 0.1
        num_classes=24, # default 1000
        learn_sigma=True,
        moe_num_experts=10,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
 
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.device = torch.cuda.current_device()
    #加入选好的LLM再置其参数为非训练！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
        
        #################################-3d prior block with cross attention-######################################
        
       # self.appear_linear = nn.Linear(768, hidden_size)
       # self.c_appear_mlp = MaskedMLP(hidden_size=hidden_size, mlp_ratio=mlp_ratio // 2, N_max=32)
        
       # self.view_linear = nn.Linear(768, hidden_size)
       # self.c_view_mlp = MaskedMLP(hidden_size=hidden_size, mlp_ratio=mlp_ratio // 2, N_max=65)
        
        
        # self.prior_3d_block = Spatial3DPriorModule(in_channels, img_emb_dim=input_size, hidden_size=hidden_size, text_embed_dim=768)
        # self.first_DiT_block = FirstDiTBlock(input_size, hidden_size, num_heads, mlp_ratio=mlp_ratio)
        
        # ========================= Skip Connection =========================
        # norm_layer = FP32_Layernorm
        # self.skip_norm = norm_layer(2 * hidden_size, elementwise_affine=True, eps=1e-6)
        # self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        
        # norm_layer = FP32_Layernorm
        # self.cond_norm = norm_layer(2 * hidden_size, elementwise_affine=True, eps=1e-6)
        # self.cond_linear = nn.Linear(2 * hidden_size, hidden_size)
        #######################################################################################
        
        self.blocks = nn.ModuleList([
            DiTBlock(input_size, hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()
        #######################################################################################
        # # 加载 LLaMA 8B 模型
        # self.llama_model = AutoModelForCausalLM.from_pretrained(
        #         "model/LLaMA",  # LLaMA-8B 模型路径
        #         torch_dtype=torch.float16,  # 降低显存占用
        #         output_hidden_states=True,  # 关键参数：输出所有层的隐藏状态
        #         use_cache=False  # 关闭 cache，避免占用额外显存
        #     ).cuda()
        # # 冻结所有参数，确保不训练
        # self.llama_model.requires_grad_(False)
        # self.llama_model.eval()  # 设置为推理模式
        ###############################################################################################################
        # # 加载 Tokenizer
        # self.llama_tokenizer = AutoTokenizer.from_pretrained("model/LLaMA", use_fast=False)
        # self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token
        # self.llama_tokenizer.padding_side = "right"
        
        # if "<IMG>" not in self.llama_tokenizer.get_vocab():
        #     self.llama_tokenizer.add_tokens(["<IMG>"])
        #     self.llama_model.resize_token_embeddings(len(self.llama_tokenizer))

        # print('LLaMA-8B feature extractor initialized.')
        # self.fusion_mlp = FusionMLPWithAttention(x_dim=1024, text_dim = 768,hidden_dim=4096).cuda()  # 1024是VAE的latent特征维度
        #######################################################################################
        # Segmentation latent processor (e.g., MLP)
        self.seg_latent_processor = SegLatentProcessor()

        # MoE condition fuser
        self.condition_fuser = MoEConditionFuser(
            seg_channels = hidden_size,
            text_dim = 768,
            out_dim = hidden_size,
            num_experts = moe_num_experts,
            t_embed_dim = hidden_size
        )
        print('MoE initialized.')
        # [新增] 结构特征投影层
        # 作用：把 struct_vec 激活一下，然后和 t 相加
        self.struct_proj = nn.Sequential(
            nn.Linear(128, hidden_size),
            nn.SiLU(), # 加一个非线性激活，让融合更顺滑
            nn.Linear(hidden_size, hidden_size) # 可选：再过一层 Linear 增强拟合
        )
        # 为了让训练初期不受影响，可以将最后一层初始化为 0 (Zero Initialization)
        # 这样一开始 struct_proj 输出全为 0，相当于没加，随着训练逐渐引入结构信息
        nn.init.zeros_(self.struct_proj[-1].weight)
        nn.init.zeros_(self.struct_proj[-1].bias)
        print('Struct proj initialized.')
        # MoE for bag feature
        # self.condition_fuser_bag = MoEConditionFuser(
        #     seg_channels = hidden_size,
        #     text_dim = 768,
        #     out_dim = hidden_size,
        #     num_experts = 4,
        #     t_embed_dim = hidden_size
        # )

        self.last_vis_data = None

        # 对齐大模型特征和T5特征所需要的线性层
        # self.align4llmandt5 = nn.Linear(4096,768)
        # 上面的换成MLP形式
        self.align4llmandt5 = nn.Sequential(
            nn.Linear(4096, 2048), # 1. 压缩
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, 768) # 2. 投影
        )
        # 反向对齐：把LLM的特征对齐到 DiT 的 hidden_size !!!!!!
        self.alignback = nn.Sequential(
            nn.Linear(768, 2048), # 1. 升维
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, 4096) # 2. 投影
        )
        # 2. LLM 特征映射 (建议：如果在Block外做一次映射更省显存，但这里保留也行)
        self.easycombine = nn.Sequential(
            nn.LayerNorm(4096),
            nn.Linear(4096, 2048),
            nn.GELU(),
            nn.Linear(2048, hidden_size),
        )

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs


    # faster implementation with checkpointing
    def ckpt_wrapper(self, module):
        def ckpt_forward(*inputs):
            outputs = module(*inputs)
            return outputs
        return ckpt_forward
    
    def forward(self, x, t, y, text_appear_feat ,segmfeature,prefeature,attention_mask=None):
    #def forward(self, x, t, x_start, y, mesh_src, text_view_feat, text_appear_feat, debug_iters=None, text_view=None, text_appear=None):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        # print(f"x.shape: {x.shape}, text_appear_feat.shape: {text_appear_feat.shape}")
        #################### 添加LLM提取特征的代码 ####################
        # batch_size = x.shape[0] #？
        # # prompt_texts = ["Please scan the vae feature of a image and its text,then predict a suitable feature that can be used in generating task after cross attention with the vae feature of image." for _ in range(batch_size)]
        # prompt_texts = ["<IMG>Scan this attention map of img latent feature(I get it from vae.encode().latent_dist.sample().mul_(0.18215) and its text feature(T5)),reconstruct and output detail feature map please."for _ in range(batch_size)]
        # # 使用 Tokenizer 获取文本 token ids 和 attention mask
        # inputs = self.llama_tokenizer(prompt_texts, return_tensors="pt", padding=True, truncation=True)
        # input_ids = inputs["input_ids"]             # [B, seq_length]
        # input_ids = input_ids.to(self.device)
        # attention_mask = inputs["attention_mask"]
        # # 获取文本嵌入：使用 LLaMA 模型内部的嵌入层
        # # 注意不同模型的调用方式可能有所不同，这里以 llama_model.model.embed_tokens 为例
        # text_embeddings = self.llama_model.model.embed_tokens(input_ids)  # [B, seq_length, 4096]

        # #x_dim = x.shape[-1]                 # 动态获取 x 的维度
        # #text_dim = text_appear_feat.shape[-1]  # 动态获取文本特征维度
        # # x_dim = x.shape[1] * x.shape[2] * x.shape[3]  # 动态获取 x 的维度
        # # text_dim = text_appear_feat.shape[1] * text_appear_feat.shape[2]  # 动态获取文本特征维度
        # # print("x_dim:",x_dim)
        # # print("text_dim:",text_dim)
        # # 得到融合后的特征，形状为 [B, 4096]
        # # fusion_mlp = FusionMLP(x_dim=x_dim, text_dim=text_dim, hidden_dim=4096)
        # imgAndtextFeature = self.fusion_mlp(x, text_appear_feat)
        # # print(f"imgAndtextFeature.shape: {imgAndtextFeature.shape}")

        # # 将融合后的特征作为一个额外的 token，扩展一个维度
        # fused_token = imgAndtextFeature.unsqueeze(1).to(torch.float16)   # [B, 1, 4096]；转换为 float16，没办法，llama_model要是float32会爆显存
        # fused_token = fused_token.to(self.device)
        # # 将 fused_token 与文本 prompt 的 token 嵌入拼接，形成新的输入序列
        # combined_embeddings = torch.cat([fused_token, text_embeddings], dim=1)  # [B, 1+seq_length, 4096]
        # # print(f"combined_embeddings.shape: {combined_embeddings.shape}")

        # # 构造新的 attention mask：为 fused_token 添加全1向量
        # fused_mask = torch.ones(batch_size, 1, dtype=torch.long)
        # combined_attention_mask = torch.cat([fused_mask, attention_mask], dim=1)  # [B, 1+seq_length]
        
        # # 后添加： 构造 position_ids：0..(1+S-1)
        # seq_len     = combined_embeddings.size(1)
        # position_ids = torch.arange(
        #     seq_len, device=self.device
        # ).unsqueeze(0).expand(batch_size, -1)  # [B, 1+S]

        # with torch.no_grad():
        #     outputs = self.llama_model(
        #         inputs_embeds=combined_embeddings,
        #         attention_mask=combined_attention_mask,
        #         position_ids=position_ids,                # 对齐位置信息
        #         return_dict=True,
        #         output_hidden_states=True
        #     )

        # # 例如，取最后一层隐藏状态，其形状为 [B, 1+seq_length, 4096]
        # last_hidden_state = outputs.hidden_states[-1]
        # # 如果希望得到全局的预测生成特征，可以选择取融合 token 的输出（通常是序列的第一个 token）
        # prefeature = last_hidden_state[:, 0, :]  # [B, 4096]
        # print("Prefeature shape:", prefeature.shape)#Prefeature shape: torch.Size([4, 4096])float16，如果后面要和x做计算，需要转换为float32
        ############################################ori DiT#####################################################################

        # orgin_x = x_start
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)                   # (N, D)
       
        # 得到原始训练图像的patch embedding
        # origin_x = self.origin_x_embedder(orgin_x) + self.origin_pos_embed  # (N, T, D), where T = H * W / patch_size ** 2

        # if debug_iters != None and debug_iters % 100 == 0:
        #     print("debug_iters",debug_iters)
        #     print("DiT_block_in_x",x.shape,x.min(),x.max(),x.mean())
        
        
        
        
        #c_appear = self.appear_linear(text_appear_feat)
        #c_appear_embeding = self.c_appear_mlp(c_appear)
        
        #c_view = self.view_linear(text_view_feat)
        #c_view_embeding = self.c_view_mlp(c_view)
        
        # cross atten with mesh src
        #mesh_src = self.x_embedder(mesh_src) + self.pos_embed
        # c_view_prior = self.prior_3d_block(x, mesh_src, c_view, c_appear)
        
        
        # if debug_iters != None and debug_iters % 100 == 0:
        #     print("c_appear",c_appear.shape,c_appear.min(),c_appear.max(),c_appear.mean())
        #     print("c_view",c_view.shape,c_view.min(),c_view.max(),c_view.mean())
        ##########################seg latent feature##########################
        # seg_src_latent 是经过 VAE 编码后的 [B, 4, H, W]
        seg_feat = self.seg_latent_processor(segmfeature)          # [B, C_seg, H, W]
        ############################TODO：考虑把t搞进去？？？？？？？？？？##########################
        # cond_feat,visualize_gate_weights,expert_attns  = self.condition_fuser(seg_feat, text_appear_feat , c)        # [B, C_cond, H, W]
        cond_feat,struct, _, _, _ = self.condition_fuser(seg_feat, text_appear_feat)
        # Flatten for DiT cross-attn
        cond_tokens = cond_feat.flatten(2).transpose(1, 2)  # [B, H*W, C_cond]
        ##########################TODO:bag moe#################################
        # cond_feat_bag,visualize_gate_weights,expert_attns  = self.condition_fuser_bag(seg_feat, bag_feat , c)        # [B, C_cond, H, W]
        # cond_feat_bag, _, _ = self.condition_fuser_bag(seg_feat, bag_feat, c)
        # cond_tokens_bag = cond_feat_bag.flatten(2).transpose(1, 2)  # [B, H*W, C_cond]

        # cond_tokens_withbag = torch.cat([cond_tokens, cond_tokens_bag], dim=1)  # [B, H*W*2, C_cond]

        ##########################对齐LLAMA和T5特征##########################
        align_prefeature = self.align4llmandt5(prefeature)  # [B, 768]
        # !!!!!!
        prefeature = prefeature + self.alignback(align_prefeature)  # [B, 4096] 反向回归，保持prefeature不变

        #########################LLM 特征映射 (在Block外做映射更省显存)#########################
        prefeature = prefeature.to(x.dtype)
        proj_llm = self.easycombine(prefeature) # [B, H]

        c = t + self.struct_proj(struct) # (N, D)
            
    #在这里将图像特征和appear_outputs融合，然后输入给LLM得到“生成prompt”，将此结果和x一起输入给DiTblock！！！！！！！！！！！！！！！！
       # all_x = []
        for block in self.blocks:            
            # # insert condition feature like controlnet
            # cat = torch.cat([x, c_appear], dim=-1)
            # cat = self.skip_norm(cat)
            # x = self.skip_linear(cat)
           
            # 2) concat
            # cat = torch.cat([c, c_appear], dim=1)
            # cat = self.cond_norm(cat)
            # c = self.cond_linear(cat)
            
            #x = block(x, c, prefeature,cond_tokens_withbag)#x = block(x, c, prefeature,cond_tokens)# x = block(x, c)
            x = block(x, c, proj_llm, cond_tokens)
            
            # print("x.shape of DiT Block:", x.shape)   
           # x, middle_x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, c, c_appear, c_appear_embeding, c_view, c_view_embeding, use_reentrant=False)   # (N, T, D)
            # save every block output for view loss
           # all_x.append(middle_x)
            
        # if debug_iters != None and debug_iters % 100 == 0:
        #     print("DiT_block_out_x",x.shape,x.min(),x.max(),x.mean())
            
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x,align_prefeature,text_appear_feat#对齐prefeature和text_appear_feat # ,visualize_gate_weights,expert_attns#, mesh_src, all_x #可视化 #, c_view, c_appear
    
    def forward_with_cfg(self, x, t, y, cfg_scale,text_appear_feat,segmfeature,prefeature):
    #def forward_with_cfg(self, x, t, x_start, y, mesh_src, text_view_feat, text_appear_feat, cfg_scale, debug_iters=None,text_view=None,text_appear=None):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
       # model_out, _, _ = self.forward(combined, t, x_start, y, mesh_src, text_view_feat, text_appear_feat, debug_iters)
        # model_out,visualize_gate_weights,expert_attns = self.forward(combined, t, y,text_appear_feat,segmfeature,prefeature)

        # #########################LLM 特征映射 (在Block外做映射更省显存)#########################
        # prefeature = prefeature.to(x.dtype) 
        # proj_llm = self.easycombine(prefeature) # [B, H]

        model_out,_,_ = self.forward(combined, t, y,text_appear_feat,segmfeature,prefeature)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        
        # Store the conditional visualization data in the class attribute
        # self.last_vis_data = {
        #     'gate_weights': visualize_gate_weights.detach().cpu(),
        #     'expert_attns': expert_attns.detach().cpu()
        # }
        
        return torch.cat([eps, rest], dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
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
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   DiT Configs                                  #
#################################################################################

def DiT_XL_2(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def DiT_XL_4(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def DiT_XL_8(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def DiT_L_2(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def DiT_L_4(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def DiT_L_8(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def DiT_B_2(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def DiT_B_4(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def DiT_B_8(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def DiT_S_2(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_S_4(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def DiT_S_8(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


DiT_models = {
    'DiT-XL/2': DiT_XL_2,  'DiT-XL/4': DiT_XL_4,  'DiT-XL/8': DiT_XL_8,
    'DiT-L/2':  DiT_L_2,   'DiT-L/4':  DiT_L_4,   'DiT-L/8':  DiT_L_8,
    'DiT-B/2':  DiT_B_2,   'DiT-B/4':  DiT_B_4,   'DiT-B/8':  DiT_B_8,
    'DiT-S/2':  DiT_S_2,   'DiT-S/4':  DiT_S_4,   'DiT-S/8':  DiT_S_8,
}

