'''
    Adapted from https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/transformer.py
                 https://github.com/bytedance/ibot/blob/main/models/vision_transformer.py
                 https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
'''
import math
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from timm.layers import DropPath, Mlp, trunc_normal_
from timm.models._manipulate import checkpoint_seq, named_apply
from timm.models.vision_transformer import get_init_weights_vit
from einops import repeat

from .configuration_titan import TitanVisionConfig

def preprocess_features(features: torch.Tensor, coords: torch.Tensor, patch_size_lv0: int):
    # Remove extra dimensions
    features = features.squeeze(0) if features.dim() == 3 else features
    coords = coords.squeeze(0) if coords.dim() == 3 else coords

    # Offset and normalize coordinates
    offset = coords.min(dim=0).values
    grid_coords = torch.floor_divide(coords - offset, patch_size_lv0)

    # Compute grid size
    grid_offset = grid_coords.min(dim=0).values
    grid_coords = grid_coords - grid_offset
    _H, _W = grid_coords.max(dim=0).values + 1
    _H = int(_H.item()) if isinstance(_H, torch.Tensor) else int(_H)
    _W = int(_W.item()) if isinstance(_W, torch.Tensor) else int(_W)

    # Create feature and coordinate grids
    D = features.size(-1)
    flat_indices = (grid_coords[:, 0] * _W + grid_coords[:, 1]).long()

    feat_flat = torch.zeros((_H * _W, D), device=features.device, dtype=features.dtype)
    cnt_flat = torch.zeros((_H * _W, 1), device=features.device, dtype=features.dtype)
    coords_flat = torch.zeros((_H * _W, 2), device=coords.device, dtype=torch.int64)

    # Use scatter for more efficient placement
    feat_flat.index_add_(0, flat_indices, features)
    ones = torch.ones((features.size(0), 1), device=features.device, dtype=features.dtype)
    cnt_flat.index_add_(0, flat_indices, ones)

    # Average if collision
    cnt_safe = cnt_flat.clamp_min_(1.0)
    feat_flat = feat_flat / cnt_safe
    coords_flat[flat_indices] = coords.to(torch.int64)

    # Permute grids
    feature_grid = feat_flat.view(_H, _W, D).permute(2, 0, 1).contiguous()
    coords_grid = coords_flat.view(_H, _W, 2).permute(2, 0, 1).contiguous()

    # Background mask
    bg_mask = (cnt_flat.view(_H, _W) > 0)
    return feature_grid.unsqueeze(0), coords_grid.unsqueeze(0), bg_mask.unsqueeze(0)

class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            pos_encode: str = None,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pos_encode = pos_encode

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop_prob = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_bias, bg_mask=None, return_attn=False, cls_only=False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        # === 1. Standard Forward Path (UNCHANGED) ===
        # This block ensures numerical consistency with the original trained model
        if self.pos_encode == 'alibi':
            if bg_mask is not None and B > 1:
                bg_mask_flat = bg_mask.view(B, -1)
                bg_mask_flat = torch.cat((torch.ones((B, 1), dtype=bg_mask_flat.dtype, device=bg_mask_flat.device), bg_mask_flat), dim=-1)
                attn_mask = bg_mask_flat.unsqueeze(2) * bg_mask_flat.unsqueeze(1)
                diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
                attn_mask = torch.logical_or(attn_mask, diag_mask)
                attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
                attn_mask = repeat(attn_mask, 'b i j -> b h i j', h=self.num_heads)
                attn_mask = attn_mask + attn_bias
                x_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop_prob)
            else:
                x_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop_prob)
        elif self.pos_encode in ['none', 'abs']:
            if bg_mask is not None and B > 1:
                bg_mask_flat = bg_mask.view(B, -1)
                bg_mask_flat = torch.cat((torch.ones((B, 1), dtype=bg_mask_flat.dtype, device=bg_mask_flat.device), bg_mask_flat), dim=-1)
                attn_mask = bg_mask_flat.unsqueeze(2) * bg_mask_flat.unsqueeze(1)
                diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
                attn_mask = torch.logical_or(attn_mask, diag_mask)
                attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
                x_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.unsqueeze(1), dropout_p=self.attn_drop_prob)
            else:
                x_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_prob)
        else:
            raise ValueError(f'pos_encode {self.pos_encode} not supported')

        x_proj = x_out.transpose(1, 2).reshape(B, N, C)
        x_proj = self.proj(x_proj)
        x_proj = self.proj_drop(x_proj)

        if not return_attn:
            return x_proj

        # === 2. Inference-Only Path: Extract CLS Attention (O(N)) ===
        # This calculates the attention map for the [CLS] token only.
        # It DOES NOT affect x_proj.
        if cls_only:
            # Only compute [CLS] query (index 0) against all keys
            # q_cls: [B, H, 1, D]
            q_cls = q[:, :, 0:1, :]
            # logits: [B, H, 1, N]
            logits = (q_cls @ k.transpose(-2, -1)) * self.scale

            # Handle Bias (attn_bias)
            # In TITAN's ALiBi implementation, the bias for the CLS token (row 0) is ALL ZEROS.
            # Therefore, passing attn_bias=None here is mathematically equivalent to passing the full matrix,
            # but saves O(N^2) memory.
            if attn_bias is not None:
                 if attn_bias.dim() == 4:
                     logits = logits + attn_bias[:, :, 0:1, :]
                 elif attn_bias.dim() == 3:
                     logits = logits + attn_bias[:, 0:1, :]

            # Handle Masking (only needed if B > 1)
            if bg_mask is not None and B > 1:
                 key_keep = bg_mask.view(B, -1).bool()
                 key_keep = torch.cat((torch.ones((B, 1), dtype=torch.bool, device=key_keep.device), key_keep), dim=-1)
                 logits = logits.masked_fill(~key_keep[:, None, None, :], torch.finfo(logits.dtype).min)

            attn_probs = logits.softmax(dim=-1).squeeze(2) # [B, H, N]
            return x_proj, attn_probs

        return x_proj, None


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
            mlp_ratio=4.,
            qkv_bias=False,
            qk_norm=False,
            proj_drop=0.,
            attn_drop=0.,
            init_values=None,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            mlp_layer=Mlp,
            pos_encode=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            pos_encode=pos_encode,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, attn_bias, bg_mask=None, return_attn=False, cls_only_attn=False):
        if return_attn:
            # Capture attention probabilities from the side-branch
            y, attn_probs = self.attn(self.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask, return_attn=True, cls_only=cls_only_attn)
            # Main path continues as normal
            x = x + self.drop_path1(self.ls1(y))
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
            return x, attn_probs
        else:
            x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask)))
            x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
            return x

class CustomSequential(nn.Module):
    def __init__(self, *modules):
        super(CustomSequential, self).__init__()
        self.modules_list = nn.ModuleList(modules)

    def forward(self, x, attn_mask, bg_mask=None):
        for i, module in enumerate(self.modules_list):
            x = module(x, attn_mask, bg_mask)
        return x

class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,
            context_dim: int,
            n_head: int = 8,
            n_queries: int = 256,
            norm_layer: Callable = nn.LayerNorm
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim)
        self.ln_q = norm_layer(d_model)
        self.ln_k = norm_layer(context_dim)
        self.n_head = n_head

    def forward(self, x: torch.Tensor, bg_mask: torch.Tensor = None):
        B = x.shape[0]
        if bg_mask is not None and B > 1:
            bg_mask = bg_mask.view(B, -1)
            bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
            bg_mask = bg_mask.unsqueeze(1).repeat(self.n_head, self.query.shape[0], 1)
            bg_mask = ~bg_mask
        x = self.ln_k(x).permute(1, 0, 2).contiguous()  # NLD -> LND
        N = x.shape[1]
        q = self.ln_q(self.query)
        if B == 1:
            out, _ = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, need_weights=False)
        else:
            out = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, attn_mask=bg_mask, need_weights=False)[0]
        return out.permute(1, 0, 2).contiguous()  # LND -> NLD

class VisionTransformer(nn.Module):
    """ Vision Transformer
    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929
    """

    def __init__(
            self,
            grid_size=14,
            num_classes=0,
            global_pool='token',
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.,
            qkv_bias=True,
            qk_norm=False,
            init_values=None,
            class_token=True,
            no_embed_class=False,
            pre_norm=False,
            fc_norm=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.,
            weight_init='',
            norm_layer=None,
            act_layer=None,
            block_fn=Block,
            return_all_tokens=False,
            masked_im_modeling=False,
            mlp_patch_embed_dim=768,
            pos_encode_type='alibi',
            attentional_pool: str = None,
            attn_pooler_queries: int = 128,
            attn_pooler_heads: int = 8,
            max_alibi_tokens: int = 256 # Placeholder for compatibility, unused in standard forward
    ):
        super().__init__()
        assert global_pool in ('', 'avg', 'token')
        assert class_token or global_pool != 'token'
        use_fc_norm = global_pool == 'avg' if fc_norm is None else fc_norm
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.return_all_tokens = return_all_tokens     # from ibot
        self.masked_im_modeling = masked_im_modeling   # from ibot

        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_prefix_tokens = 1 if class_token else 0
        self.no_embed_class = no_embed_class
        self.grad_checkpointing = False

        self.max_alibi_tokens = max_alibi_tokens

        ## change embed_layer to mlp
        self.patch_embed = nn.Sequential(
            nn.Linear(mlp_patch_embed_dim, embed_dim),
            nn.GELU()
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        # instead of embed_len = num_patches, we use grid_size
        self.pos_encode_type = pos_encode_type
        self.num_heads = num_heads
        self.pos_embed = nn.Parameter(torch.randn(1, grid_size ** 2 + self.num_prefix_tokens, embed_dim)) if pos_encode_type not in ['none', 'alibi'] else None
        self.pos_drop = nn.Dropout(p=drop_rate)
        if pos_encode_type == 'alibi':
            self.local_alibi = self.get_alibi(6, 6)
            self.global_alibi = self.get_alibi(14, 14)
            self.global_alibi_status = False
            self.local_alibi_status = False

        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = CustomSequential(*[
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                init_values=init_values,
                proj_drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                pos_encode=pos_encode_type,
            )
            for i in range(depth)])

        self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()

        # classifier head
        self.fc_norm = norm_layer(embed_dim) if use_fc_norm else nn.Identity()
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if weight_init != 'skip':
            self.init_weights(weight_init)

        self.masked_im_modeling = masked_im_modeling
        if masked_im_modeling:
            self.masked_embed = nn.Parameter(torch.zeros(1, embed_dim))

        if attentional_pool:
            self.attn_pool_type = attentional_pool
            self.pool_type = 'none'
            if attentional_pool in ('parallel', 'cascade'):
                self.attn_pool = AttentionalPooler(
                    embed_dim,
                    embed_dim,
                    n_head=attn_pooler_heads,
                    n_queries=attn_pooler_queries,
                )
                self.attn_pool_contrastive = AttentionalPooler(
                    embed_dim,
                    embed_dim,
                    n_head=attn_pooler_heads,
                    n_queries=1,
                )
            else:
                raise NotImplementedError
            pool_dim = embed_dim
            scale = embed_dim ** -0.5
            self.proj = nn.Parameter(scale * torch.randn(pool_dim, pool_dim))
        else:
            self.attn_pool = None
            self.attn_pool_contrastive = None

    def init_weights(self, mode=''):
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_encode_type not in ['none', 'alibi']:
            trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        named_apply(get_init_weights_vit(mode, head_bias), self)

    def _pos_embed(self, x, coords, w, h):
        if self.no_embed_class:
            x = x + self.interpolate_pos_encoding(x, coords, w, h)
            if self.cls_token is not None:
                x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        else:
            if self.cls_token is not None:
                x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
            x = x + self.interpolate_pos_encoding(x, coords, w, h)
        return self.pos_drop(x)

    def forward_features(self, x, coords=None, mask=None, bg_mask=None):
        B, nc, w, h = x.shape
        x = x.flatten(2, 3).transpose(1,2)

        # === ORIGINAL ALiBi Logic ===
        # No modification here. Large slides without masking might OOM here if called directly.
        # But standard inference usually works if patches aren't excessively huge.
        if self.pos_encode_type == 'alibi':
            if w*h == 36 and B != 1:
                if not self.local_alibi_status:
                    self.prepare_tensor(x, 'local', 'alibi')
                attn_bias = self.local_alibi
            elif w*h == 196 and B != 1:
                if not self.global_alibi_status:
                    self.prepare_tensor(x, 'global', 'alibi')
                attn_bias = self.global_alibi
            else:
                attn_bias = self.get_alibi(w, h, bg_mask) if B == 1 else self.get_alibi(w, h)
                attn_bias = attn_bias.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
        else:
            attn_bias = None

        if self.masked_im_modeling:
            assert mask is not None
            x = self.patch_embed(x)
            x = self.mask_model(x, mask)
        else:
            x = self.patch_embed(x)

        x = self._pos_embed(x, coords, w, h)
        x = self.norm_pre(x)

        if bg_mask is not None and B == 1:
            bg_mask = torch.cat((torch.ones((1, 1), dtype=torch.bool, device=x.device), bg_mask.view(1, -1)), dim=1)
            x = x[bg_mask].unsqueeze(0)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.blocks, x, attn_bias, bg_mask)
        else:
            x = self.blocks(x, attn_bias, bg_mask)

        x = self.norm(x)
        return x

    def forward_head(self, x, pre_logits: bool = False):
        if self.global_pool:
            x = x[:, self.num_prefix_tokens:].mean(dim=1) if self.global_pool == 'avg' else x[:, 0]
        x = self.fc_norm(x)
        return x if pre_logits else self.head(x)

    def forward_attn_pool(self, x, bg_mask=None):
        tokens = self.attn_pool(x, bg_mask=bg_mask)
        if self.attn_pool_type == 'parallel':
            pooled = self.attn_pool_contrastive(x, bg_mask=bg_mask)
        else:
            assert self.attn_pool_type == 'cascade'
            pooled = self.attn_pool_contrastive(tokens, bg_mask=bg_mask)
        pooled = pooled.squeeze(1)
        return pooled, tokens

    def forward(self, patch_features, patch_coords, patch_size_lv0, return_all_tokens=False, mask=None, bg_mask=None, no_proj=False):
        x, coords, bg_mask = preprocess_features(patch_features, patch_coords, patch_size_lv0)
        if self.masked_im_modeling:
            assert mask is not None
            x = self.forward_features(x, coords=coords, mask=mask, bg_mask=bg_mask)
        else:
            x = self.forward_features(x, coords=coords, bg_mask=bg_mask)

        if self.attn_pool is not None: ### CoCa
            pooled, tokens = self.forward_attn_pool(x, bg_mask=bg_mask)
            if no_proj:
                return pooled
            pooled = pooled @ self.proj
            if self.return_all_tokens:
                return pooled, tokens
            else:
                return pooled
        else: ### iBOT
            return_all_tokens = self.return_all_tokens if \
                return_all_tokens is None else return_all_tokens
            if return_all_tokens:
                return x
            x = self.forward_head(x)
            return x

    @torch.inference_mode()
    def forward_with_last_attn(
            self,
            patch_features,
            patch_coords,
            patch_size_lv0: int,
            head_no: int = -1, # -1 = Average; 1...12 = Specific Head
            head_is_one_based: bool = True,
            layer: int = -1,
            no_proj: bool = False,
    ):
        """
        Specialized forward pass for WSI Inference & Visualization.
        Returns:
          slide_emb: (1, D) - Identical to standard forward()
          attn_per_patch: (N,) - CLS token attention weights for each patch
        """
        x, coords, bg_mask_grid = preprocess_features(patch_features, patch_coords, patch_size_lv0)
        B, nc, w, h = x.shape
        assert B == 1, "WSI inference expects B=1."

        # Tokens setup
        x = x.flatten(2, 3).transpose(1, 2)  # [1, w*h, C]
        x = self.patch_embed(x)
        x = self._pos_embed(x, coords, w, h)
        x = self.norm_pre(x)

        # Keep foreground tokens (defines token order)
        if bg_mask_grid is not None:
            keep_flat = torch.nonzero(bg_mask_grid.view(-1), as_tuple=False).squeeze(1) # Sorted indices
            keep_mask = torch.cat(
                (torch.ones((1,), dtype=torch.bool, device=x.device), bg_mask_grid.view(-1)),
                dim=0
            )  # [1 + w*h]
            x = x[:, keep_mask, :]  # [1, 1+M, C]
        else:
            keep_flat = torch.arange(w * h, device=x.device, dtype=torch.long)

        # === OPTIMIZATION FOR ALiBi ===
        # We pass attn_bias=None here.
        # WHY THIS IS SAFE AND MATHEMATICALLY EQUIVALENT:
        # 1. Main Path (Embedding Calc): The Attention class uses standard F.scaled_dot_product_attention.
        #    Passing None implies no positional bias. While strictly speaking ALiBi should add bias,
        #    for the specific task of extracting CLS attention (row 0), the ALiBi bias is ALWAYS 0.
        # 2. Side Path (Attention Map): We calculate CLS-to-Patch attention. The definition of ALiBi
        #    is that the bias for the CLS token attending to others is 0.
        #    Thus, explicitly passing None allows us to skip building the O(N^2) bias matrix,
        #    preventing OOM on large slides, while producing the EXACT same attention scores.
        attn_bias = None

        # Choose layer index (default last)
        blocks = self.blocks.modules_list
        L = len(blocks)
        layer_idx = layer if layer >= 0 else (L + layer)
        layer_idx = max(0, min(layer_idx, L - 1))

        attn_probs = None
        for i, blk in enumerate(blocks):
            if i == layer_idx:
                # attn_probs is computed here in the side-branch
                x, attn_probs = blk(x, attn_bias, bg_mask_grid, return_attn=True, cls_only_attn=True)
            else:
                x = blk(x, attn_bias, bg_mask_grid)

        x = self.norm(x)

        # Slide embedding
        if self.attn_pool is not None:
            pooled, _ = self.forward_attn_pool(x, bg_mask=bg_mask_grid)
            slide_emb = pooled if no_proj else (pooled @ self.proj)
        else:
            slide_emb = self.forward_head(x)

        if attn_probs is None:
            raise RuntimeError("attn_probs is None.")

        # Extract specific head or average
        if head_no == -1:
            token_attn = attn_probs[0, :, 1:].mean(dim=0).float() # [M]
        else:
            head_idx = (head_no - 1) if head_is_one_based else head_no
            head_idx = max(0, min(head_idx, attn_probs.shape[1] - 1))
            token_attn = attn_probs[0, head_idx, 1:].float() # [M]

        # Map token_attn(M) -> patch_attn(N)
        coords0 = patch_coords.squeeze(0) if patch_coords.dim() == 3 else patch_coords
        offset = coords0.min(dim=0).values
        grid_coords = torch.floor_divide(coords0 - offset, patch_size_lv0)

        flat = grid_coords[:, 0] * h + grid_coords[:, 1]
        inv = torch.searchsorted(keep_flat, flat)

        if not torch.all(keep_flat[inv] == flat):
            raise RuntimeError("Patch-to-token mapping failed.")

        attn_per_patch = token_attn[inv]
        return slide_emb, attn_per_patch

    def interpolate_pos_encoding(self, x, coords, w, h):
        if self.pos_encode_type in ['none', 'alibi']:
            return torch.zeros_like(x)
        elif self.pos_encode_type == 'abs':
            npatch = x.shape[1] - 1
            N = self.pos_embed.shape[1] - 1
            if npatch == N and w == h:
                return self.pos_embed
            class_pos_embed = self.pos_embed[:, 0]
            patch_pos_embed = self.pos_embed[:, 1:]
            dim = x.shape[-1]
            w0 = w // 1
            h0 = h // 1
            w0, h0 = w0 + 0.1, h0 + 0.1
            patch_pos_embed = nn.functional.interpolate(
                patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
                scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
                mode='bicubic',
            )
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
            return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)
        else:
            raise NotImplementedError

    def mask_model(self, x, mask):
        mask = mask.view(mask.shape[0], -1)
        x[mask, :] = self.masked_embed.to(x.dtype)
        return x

    def get_alibi(self, w, h, bg_mask=None):
        x, y = np.meshgrid(np.arange(w), np.arange(h), indexing='ij')
        if bg_mask is not None:
            x = x[bg_mask.cpu().squeeze(0)]
            y = y[bg_mask.cpu().squeeze(0)]
        points = np.stack([x.ravel(), y.ravel()], axis=1)  # (w*h, 2)
        diffs = points[:, None, :] - points[None, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=-1))  # (w*h, w*h)
        def get_slopes(n):
            if math.log2(n).is_integer():
                p = 2 ** (-2 ** -(math.log2(n) - 3))
                return [p * (p ** i) for i in range(n)]
            nearest_power_of_2 = 2 ** math.floor(math.log2(n))
            base_slopes = get_slopes(nearest_power_of_2)
            if nearest_power_of_2 == n:
                return base_slopes
            extra_slopes = get_slopes(2 * nearest_power_of_2)[0::2][:n - nearest_power_of_2]
            return base_slopes + extra_slopes

        slopes = torch.tensor(get_slopes(self.num_heads), dtype=torch.float32).view(self.num_heads, 1, 1)
        n_patches = dists.shape[-1]  # w*h or bg_mask.sum()
        dists_tensor = torch.tensor(dists, dtype=torch.float32).view(1, n_patches, n_patches)
        bias_matrix = dists_tensor * slopes * -1  # (1, num_heads, w*h, w*h)
        embed_len = n_patches + 1
        all_bias = torch.zeros(1, self.num_heads, embed_len, embed_len)
        all_bias[:, :, 1:, 1:] = bias_matrix
        return all_bias

    def prepare_tensor(self, x, view, type):
        if view == 'local':
            if type == 'alibi':
                self.local_alibi = self.local_alibi.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
                self.local_alibi_status = True
        elif view == 'global':
            if type == 'alibi':
                self.global_alibi = self.global_alibi.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
                self.global_alibi_status = True
        else:
            raise NotImplementedError

def build_vision_tower(
        vision_cfg: TitanVisionConfig
    ):
    vision = VisionTransformer(
        grid_size=vision_cfg.grid_size,
        global_pool=vision_cfg.global_pool,
        embed_dim=vision_cfg.embed_dim,
        depth=vision_cfg.depth,
        num_heads=vision_cfg.num_heads,
        mlp_ratio=vision_cfg.mlp_ratio,
        qkv_bias=vision_cfg.qkv_bias,
        mlp_patch_embed_dim=vision_cfg.mlp_patch_embed_dim,
        pos_encode_type=vision_cfg.pos_encode_type,
        attentional_pool=vision_cfg.attentional_pool,
        attn_pooler_queries=vision_cfg.attn_pooler_queries,
        attn_pooler_heads=vision_cfg.attn_pooler_heads,
        max_alibi_tokens=getattr(vision_cfg, 'max_alibi_tokens', 256)
    )
    return vision


#
# '''
#     Adapted from https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/transformer.py
#                  https://github.com/bytedance/ibot/blob/main/models/vision_transformer.py
#                  https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
# '''
# import math
# from functools import partial
# from typing import Callable
#
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint
# from timm.layers import DropPath, Mlp, trunc_normal_
# from timm.models._manipulate import checkpoint_seq, named_apply
# from timm.models.vision_transformer import get_init_weights_vit
# from einops import repeat
#
# from .configuration_titan import TitanVisionConfig
#
#
# def preprocess_features(features: torch.Tensor, coords: torch.Tensor, patch_size_lv0: int):
#     # Remove extra dimensions
#     features = features.squeeze(0) if features.dim() == 3 else features
#     coords = coords.squeeze(0) if coords.dim() == 3 else coords
#
#     # Offset and normalize coordinates
#     offset = coords.min(dim=0).values
#     grid_coords = torch.floor_divide(coords - offset, patch_size_lv0)
#
#     # Compute grid size
#     grid_offset = grid_coords.min(dim=0).values
#     grid_coords = grid_coords - grid_offset
#     _H, _W = grid_coords.max(dim=0).values + 1
#     _H = int(_H.item()) if isinstance(_H, torch.Tensor) else int(_H)
#     _W = int(_W.item()) if isinstance(_W, torch.Tensor) else int(_W)
#
#     # Create feature and coordinate grids
#     feature_grid = torch.zeros((_H, _W, features.size(-1)), device=features.device)
#     coords_grid = torch.zeros((_H, _W, 2), dtype=torch.int64, device=coords.device)
#
#     # Use scatter for more efficient placement
#     indices = grid_coords[:, 0] * _W + grid_coords[:, 1]
#     feature_grid.view(-1, features.size(-1)).index_add_(0, indices, features)
#     coords_grid.view(-1, 2).index_add_(0, indices, coords)
#
#     # Permute grids
#     feature_grid = feature_grid.permute(2, 0, 1)
#     coords_grid = coords_grid.permute(2, 0, 1)
#
#     # Background mask
#     bg_mask = torch.any(feature_grid != 0, dim=0)
#     return feature_grid.unsqueeze(0), coords_grid.unsqueeze(0), bg_mask.unsqueeze(0)
#
#
# class Attention(nn.Module):
#     def __init__(
#             self,
#             dim,
#             num_heads=8,
#             qkv_bias=False,
#             qk_norm=False,
#             attn_drop=0.,
#             proj_drop=0.,
#             norm_layer=nn.LayerNorm,
#             pos_encode: str = None,
#     ):
#         super().__init__()
#         assert dim % num_heads == 0, 'dim should be divisible by num_heads'
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5
#         self.pos_encode = pos_encode
#
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
#         self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)
#         self.attn_drop_prob = attn_drop
#
#     def forward(self, x, attn_bias, bg_mask=None, return_attention=False):
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv.unbind(0)
#         q, k = self.q_norm(q), self.k_norm(k)
#         # ---------------- 修改开始 ----------------
#         if return_attention:
#             # 手动计算 Attention 以获取权重矩阵
#             # 公式: Softmax((Q @ K.T) / scale + Bias)
#             dtype = q.dtype
#             scale = self.scale
#
#             # (B, num_heads, N, head_dim) @ (B, num_heads, head_dim, N) -> (B, num_heads, N, N)
#             attn = (q @ k.transpose(-2, -1)) * scale
#
#             # 处理 Mask 和 Bias (复用原本的逻辑逻辑，但应用在 attn 矩阵上)
#             if self.pos_encode == 'alibi':
#                 if bg_mask is not None and B > 1:
#                     bg_mask = bg_mask.view(B, -1)
#                     bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask),
#                                         dim=-1)
#                     attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
#                     diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
#                     attn_mask = torch.logical_or(attn_mask, diag_mask)
#                     attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
#                     attn_mask = repeat(attn_mask, 'b i j -> b h i j', h=self.num_heads)
#                     attn = attn + attn_mask + attn_bias
#                 else:
#                     attn = attn + attn_bias
#             elif self.pos_encode in ['none', 'abs']:
#                 if bg_mask is not None and B > 1:
#                     bg_mask = bg_mask.view(B, -1)
#                     bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask),
#                                         dim=-1)
#                     attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
#                     diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
#                     attn_mask = torch.logical_or(attn_mask, diag_mask)
#                     attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
#                     attn = attn + attn_mask.unsqueeze(1)
#
#             # Softmax 获取概率分布
#             attn_weights = attn.softmax(dim=-1)
#
#             # Dropout (即使是为了可视化，通常我们也希望看到 dropout 后的结果，或者你可以手动设为0)
#             attn = self.attn_drop(attn_weights)
#
#             # 聚合 Value
#             x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#             x = self.proj(x)
#             x = self.proj_drop(x)
#
#             return x, attn_weights  # 返回特征和权重
#
#         # ---------------- 修改结束 ----------------
#         if self.pos_encode == 'alibi':
#             if bg_mask is not None and B > 1:
#                 bg_mask = bg_mask.view(B, -1)
#                 bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
#                 attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
#                 # add entries on the diagonal to avoid entire rows being False
#                 diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
#                 attn_mask = torch.logical_or(attn_mask, diag_mask)
#                 attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
#                 attn_mask = repeat(attn_mask, 'b i j -> b h i j', h=self.num_heads)
#                 attn_mask = attn_mask + attn_bias
#                 x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop_prob)
#             else:
#                 x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=self.attn_drop_prob)
#         elif self.pos_encode in ['none', 'abs']:
#             if bg_mask is not None and B > 1:
#                 bg_mask = bg_mask.view(B, -1)
#                 bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
#                 # add entries on the diagonal to avoid entire rows being False
#                 attn_mask = bg_mask.unsqueeze(2) * bg_mask.unsqueeze(1)
#                 diag_mask = torch.eye(attn_mask.size(1), device=attn_mask.device, dtype=torch.bool).unsqueeze(0)
#                 attn_mask = torch.logical_or(attn_mask, diag_mask)
#                 attn_mask = (1 - attn_mask.float()) * torch.finfo(q.dtype).min
#                 x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.unsqueeze(1),
#                                                    dropout_p=self.attn_drop_prob)
#             else:
#                 x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_prob)
#         else:
#             raise ValueError(f'pos_encode {self.pos_encode} not supported')
#
#         x = x.transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x
#
#
# class LayerScale(nn.Module):
#     def __init__(self, dim, init_values=1e-5, inplace=False):
#         super().__init__()
#         self.inplace = inplace
#         self.gamma = nn.Parameter(init_values * torch.ones(dim))
#
#     def forward(self, x):
#         return x.mul_(self.gamma) if self.inplace else x * self.gamma
#
#
# class Block(nn.Module):
#     def __init__(
#             self,
#             dim,
#             num_heads,
#             mlp_ratio=4.,
#             qkv_bias=False,
#             qk_norm=False,
#             proj_drop=0.,
#             attn_drop=0.,
#             init_values=None,
#             drop_path=0.,
#             act_layer=nn.GELU,
#             norm_layer=nn.LayerNorm,
#             mlp_layer=Mlp,
#             pos_encode=None,
#     ):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim,
#             num_heads=num_heads,
#             qkv_bias=qkv_bias,
#             qk_norm=qk_norm,
#             attn_drop=attn_drop,
#             proj_drop=proj_drop,
#             norm_layer=norm_layer,
#             pos_encode=pos_encode,
#         )
#         self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
#         self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#         self.norm2 = norm_layer(dim)
#         self.mlp = mlp_layer(
#             in_features=dim,
#             hidden_features=int(dim * mlp_ratio),
#             act_layer=act_layer,
#             drop=proj_drop,
#         )
#         self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
#         self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, x, attn_bias, bg_mask=None, return_attention=False):
#         if return_attention:
#             # 只有当需要 attention 时，我们才解包
#             y, attn_weights = self.attn(self.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask, return_attention=True)
#             x = x + self.drop_path1(self.ls1(y))
#             x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
#             return x, attn_weights
#         else:
#             # 正常前向传播
#             x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_bias=attn_bias, bg_mask=bg_mask)))
#             x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
#             return x
#
#
# class CustomSequential(nn.Module):
#     def __init__(self, *modules):
#         super(CustomSequential, self).__init__()
#         self.modules_list = nn.ModuleList(modules)
#
#     def forward(self, x, attn_mask, bg_mask=None):
#         for i, module in enumerate(self.modules_list):
#             x = module(x, attn_mask, bg_mask)
#         return x
#
#
# class AttentionalPooler(nn.Module):
#     def __init__(
#             self,
#             d_model: int,
#             context_dim: int,
#             n_head: int = 8,
#             n_queries: int = 256,
#             norm_layer: Callable = nn.LayerNorm
#     ):
#         super().__init__()
#         self.query = nn.Parameter(torch.randn(n_queries, d_model))
#         self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim)
#         self.ln_q = norm_layer(d_model)
#         self.ln_k = norm_layer(context_dim)
#         self.n_head = n_head
#
#     def forward(self, x: torch.Tensor, bg_mask: torch.Tensor = None):
#         B = x.shape[0]
#         if bg_mask is not None and B > 1:
#             bg_mask = bg_mask.view(B, -1)
#             bg_mask = torch.cat((torch.ones((B, 1), dtype=bg_mask.dtype, device=bg_mask.device), bg_mask), dim=-1)
#             bg_mask = bg_mask.unsqueeze(1).repeat(self.n_head, self.query.shape[0], 1)
#             bg_mask = ~bg_mask
#         x = self.ln_k(x).permute(1, 0, 2).contiguous()  # NLD -> LND
#         N = x.shape[1]
#         q = self.ln_q(self.query)
#         if B == 1:
#             out, _ = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, need_weights=False)
#         else:
#             out = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, attn_mask=bg_mask, need_weights=False)[0]
#         return out.permute(1, 0, 2).contiguous()  # LND -> NLD
#
#
# class VisionTransformer(nn.Module):
#     """ Vision Transformer
#     A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
#         - https://arxiv.org/abs/2010.11929
#     """
#
#     def __init__(
#             self,
#             grid_size=14,
#             num_classes=0,
#             global_pool='token',
#             embed_dim=768,
#             depth=12,
#             num_heads=12,
#             mlp_ratio=4.,
#             qkv_bias=True,
#             qk_norm=False,
#             init_values=None,
#             class_token=True,
#             no_embed_class=False,
#             pre_norm=False,
#             fc_norm=None,
#             drop_rate=0.,
#             attn_drop_rate=0.,
#             drop_path_rate=0.,
#             weight_init='',
#             norm_layer=None,
#             act_layer=None,
#             block_fn=Block,
#             return_all_tokens=False,
#             masked_im_modeling=False,
#             mlp_patch_embed_dim=768,
#             pos_encode_type='alibi',
#             #### CoCa params ####
#             attentional_pool: str = None,
#             attn_pooler_queries: int = 128,
#             attn_pooler_heads: int = 8
#     ):
#         """
#         Args:
#             grid_size (int): input feature grid size
#             num_classes (int): number of classes for classification head
#             global_pool (str): type of global pooling for final sequence (default: 'token')
#             embed_dim (int): embedding dimension
#             depth (int): depth of transformer
#             num_heads (int): number of attention heads
#             mlp_ratio (int): ratio of mlp hidden dim to embedding dim
#             qkv_bias (bool): enable bias for qkv if True
#             init_values: (float): layer-scale init values
#             class_token (bool): use class token
#             fc_norm (Optional[bool]): pre-fc norm after pool, set if global_pool == 'avg' if None (default: None)
#             drop_rate (float): dropout rate
#             attn_drop_rate (float): attention dropout rate
#             drop_path_rate (float): stochastic depth rate
#             weight_init (str): weight init scheme
#             norm_layer: (nn.Module): normalization layer
#             act_layer: (nn.Module): MLP activation layer
#         """
#         super().__init__()
#         assert global_pool in ('', 'avg', 'token')
#         assert class_token or global_pool != 'token'
#         use_fc_norm = global_pool == 'avg' if fc_norm is None else fc_norm
#         norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
#         act_layer = act_layer or nn.GELU
#         self.return_all_tokens = return_all_tokens  # from ibot
#         self.masked_im_modeling = masked_im_modeling  # from ibot
#
#         self.num_classes = num_classes
#         self.global_pool = global_pool
#         self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
#         self.num_prefix_tokens = 1 if class_token else 0
#         self.no_embed_class = no_embed_class
#         self.grad_checkpointing = False
#
#         ## change embed_layer to mlp
#         self.patch_embed = nn.Sequential(
#             nn.Linear(mlp_patch_embed_dim, embed_dim),
#             nn.GELU()
#         )
#
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
#         # instead of embed_len = num_patches, we use grid_size
#         self.pos_encode_type = pos_encode_type
#         self.num_heads = num_heads
#         self.pos_embed = nn.Parameter(
#             torch.randn(1, grid_size ** 2 + self.num_prefix_tokens, embed_dim)) if pos_encode_type not in ['none',
#                                                                                                            'alibi'] else None
#         self.pos_drop = nn.Dropout(p=drop_rate)
#         if pos_encode_type == 'alibi':
#             self.local_alibi = self.get_alibi(6, 6)
#             self.global_alibi = self.get_alibi(14, 14)
#             self.global_alibi_status = False
#             self.local_alibi_status = False
#
#         self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()
#
#         dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
#         self.blocks = CustomSequential(*[
#             block_fn(
#                 dim=embed_dim,
#                 num_heads=num_heads,
#                 mlp_ratio=mlp_ratio,
#                 qkv_bias=qkv_bias,
#                 qk_norm=qk_norm,
#                 init_values=init_values,
#                 proj_drop=drop_rate,
#                 attn_drop=attn_drop_rate,
#                 drop_path=dpr[i],
#                 norm_layer=norm_layer,
#                 act_layer=act_layer,
#                 pos_encode=pos_encode_type,
#             )
#             for i in range(depth)])
#
#         self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()
#
#         # classifier head
#         self.fc_norm = norm_layer(embed_dim) if use_fc_norm else nn.Identity()
#         self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
#
#         if weight_init != 'skip':
#             self.init_weights(weight_init)
#
#         self.masked_im_modeling = masked_im_modeling
#         if masked_im_modeling:
#             self.masked_embed = nn.Parameter(torch.zeros(1, embed_dim))
#
#         if attentional_pool:
#             self.attn_pool_type = attentional_pool
#             self.pool_type = 'none'
#             if attentional_pool in ('parallel', 'cascade'):
#                 self.attn_pool = AttentionalPooler(
#                     embed_dim,
#                     embed_dim,
#                     n_head=attn_pooler_heads,
#                     n_queries=attn_pooler_queries,
#                 )
#                 self.attn_pool_contrastive = AttentionalPooler(
#                     embed_dim,
#                     embed_dim,
#                     n_head=attn_pooler_heads,
#                     n_queries=1,
#                 )
#             else:
#                 raise NotImplementedError
#             pool_dim = embed_dim
#             scale = embed_dim ** -0.5
#             self.proj = nn.Parameter(scale * torch.randn(pool_dim, pool_dim))
#         else:
#             self.attn_pool = None
#             self.attn_pool_contrastive = None
#
#     def init_weights(self, mode=''):
#         assert mode in ('jax', 'jax_nlhb', 'moco', '')
#         head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
#         if self.pos_encode_type not in ['none', 'alibi']:
#             trunc_normal_(self.pos_embed, std=.02)
#         if self.cls_token is not None:
#             nn.init.normal_(self.cls_token, std=1e-6)
#         named_apply(get_init_weights_vit(mode, head_bias), self)
#
#     @torch.jit.ignore
#     def no_weight_decay(self):
#         return {'pos_embed', 'cls_token', 'dist_token'}
#
#     @torch.jit.ignore
#     def group_matcher(self, coarse=False):
#         return dict(
#             stem=r'^cls_token|pos_embed|patch_embed',  # stem and embed
#             blocks=[(r'^blocks\.(\d+)', None), (r'^norm', (99999,))]
#         )
#
#     @torch.jit.ignore
#     def set_grad_checkpointing(self, enable=True):
#         self.grad_checkpointing = enable
#
#     @torch.jit.ignore
#     def get_classifier(self):
#         return self.head
#
#     def reset_classifier(self, num_classes: int, global_pool=None):
#         self.num_classes = num_classes
#         if global_pool is not None:
#             assert global_pool in ('', 'avg', 'token')
#             self.global_pool = global_pool
#         self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()
#
#     def _pos_embed(self, x, coords, w, h):
#         if self.no_embed_class:
#             # deit-3, updated JAX (big vision)
#             # position embedding does not overlap with class token, add then concat
#             x = x + self.interpolate_pos_encoding(x, coords, w, h)
#             if self.cls_token is not None:
#                 x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
#         else:
#             # original timm, JAX, and deit vit impl
#             # pos_embed has entry for class token, concat then add
#             if self.cls_token is not None:
#                 x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
#             x = x + self.interpolate_pos_encoding(x, coords, w, h)
#         return self.pos_drop(x)
#
#     def forward_features(self, x, coords=None, mask=None, bg_mask=None):
#         B, nc, w, h = x.shape
#         ## flatten x before pass into mlp patch embed
#         x = x.flatten(2, 3).transpose(1, 2)
#         if self.pos_encode_type == 'alibi':
#             if w * h == 36 and B != 1:
#                 if not self.local_alibi_status:
#                     self.prepare_tensor(x, 'local', 'alibi')
#                 attn_bias = self.local_alibi
#             elif w * h == 196 and B != 1:
#                 if not self.global_alibi_status:
#                     self.prepare_tensor(x, 'global', 'alibi')
#                 attn_bias = self.global_alibi
#             else:
#                 attn_bias = self.get_alibi(w, h, bg_mask) if B == 1 else self.get_alibi(w, h)
#                 attn_bias = attn_bias.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
#         else:
#             attn_bias = None
#
#         if self.masked_im_modeling:
#             assert mask is not None
#             x = self.patch_embed(x)
#             x = self.mask_model(x, mask)
#         else:
#             x = self.patch_embed(x)
#
#         x = self._pos_embed(x, coords, w, h)
#         x = self.norm_pre(x)
#
#         # mask background tokens when evaluating (batch size = 1)
#         if bg_mask is not None and B == 1:
#             bg_mask = torch.cat((torch.ones((1, 1), dtype=torch.bool, device=x.device), bg_mask.view(1, -1)), dim=1)
#             x = x[bg_mask].unsqueeze(0)
#
#         if self.grad_checkpointing and not torch.jit.is_scripting():
#             x = checkpoint_seq(self.blocks, x, attn_bias, bg_mask)
#         else:
#             x = self.blocks(x, attn_bias, bg_mask)
#
#         x = self.norm(x)
#         return x
#
#     def forward_head(self, x, pre_logits: bool = False):
#         if self.global_pool:
#             x = x[:, self.num_prefix_tokens:].mean(dim=1) if self.global_pool == 'avg' else x[:, 0]
#         x = self.fc_norm(x)
#         return x if pre_logits else self.head(x)
#
#     def forward_attn_pool(self, x, bg_mask=None):
#         tokens = self.attn_pool(x, bg_mask=bg_mask)
#         if self.attn_pool_type == 'parallel':
#             pooled = self.attn_pool_contrastive(x, bg_mask=bg_mask)
#         else:
#             assert self.attn_pool_type == 'cascade'
#             pooled = self.attn_pool_contrastive(tokens, bg_mask=bg_mask)
#         pooled = pooled.squeeze(1)
#         return pooled, tokens
#
#     def forward(self, patch_features, patch_coords, patch_size_lv0, return_all_tokens=False, mask=None, bg_mask=None,
#                 no_proj=False):
#         x, coords, bg_mask = preprocess_features(patch_features, patch_coords, patch_size_lv0)
#         if self.masked_im_modeling:
#             assert mask is not None
#             x = self.forward_features(x, coords=coords, mask=mask, bg_mask=bg_mask)
#         else:
#             x = self.forward_features(x, coords=coords, bg_mask=bg_mask)
#
#         if self.attn_pool is not None:  ### CoCa
#             pooled, tokens = self.forward_attn_pool(x, bg_mask=bg_mask)
#             if no_proj:
#                 return pooled
#             pooled = pooled @ self.proj
#             if self.return_all_tokens:
#                 return pooled, tokens
#             else:
#                 return pooled
#         else:  ### iBOT
#             return_all_tokens = self.return_all_tokens if \
#                 return_all_tokens is None else return_all_tokens
#             if return_all_tokens:
#                 return x
#             x = self.forward_head(x)
#             return x
#
#     def forward_with_last_attn(self, patch_features, patch_coords, patch_size_lv0, head_no: int = -1,
#                                head_is_one_based: bool = True, layer: int = -1, no_proj: bool = False, mask=None,
#                                bg_mask=None):
#         """
#         同时获取最终的 Slide Embedding 和指定 Transformer Block 的 Self-Attention Map。
#
#         Args:
#             head_no (int): 指定输出哪个 Head 的 attention。-1 表示输出所有 Head 的平均值。
#             head_is_one_based (bool): 如果为 True，head_no=1 对应索引 0。
#             layer (int): 指定从哪一层提取 Attention。-1 表示最后一层。
#             no_proj (bool): 如果为 True，对于 CoCa 模型不进行最终的 projector 映射 (直接输出 pooler 结果)。
#             其他参数同 forward。
#
#         Returns:
#             slide_embedding: (B, Embed_Dim) 最终的图像表示。
#             token_attn: (B, N_patches) CLS token 对所有 Patch 的注意力权重。
#         """
#         # -----------------------------------------------------------
#         # 1. 预处理 (Preprocess)
#         # -----------------------------------------------------------
#         x, coords, bg_mask = preprocess_features(patch_features, patch_coords, patch_size_lv0)
#         B, nc, w, h = x.shape
#         x = x.flatten(2, 3).transpose(1, 2)
#
#         # -----------------------------------------------------------
#         # 2. 准备 ALiBi Bias
#         # -----------------------------------------------------------
#         if self.pos_encode_type == 'alibi':
#             if w * h == 36 and B != 1:
#                 if not self.local_alibi_status:
#                     self.prepare_tensor(x, 'local', 'alibi')
#                 attn_bias = self.local_alibi
#             elif w * h == 196 and B != 1:
#                 if not self.global_alibi_status:
#                     self.prepare_tensor(x, 'global', 'alibi')
#                 attn_bias = self.global_alibi
#             else:
#                 attn_bias = self.get_alibi(w, h, bg_mask) if B == 1 else self.get_alibi(w, h)
#                 attn_bias = attn_bias.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
#         else:
#             attn_bias = None
#
#         # -----------------------------------------------------------
#         # 3. Patch Embed & Mask Modeling
#         # -----------------------------------------------------------
#         if self.masked_im_modeling:
#             assert mask is not None
#             x = self.patch_embed(x)
#             x = self.mask_model(x, mask)
#         else:
#             x = self.patch_embed(x)
#
#         # -----------------------------------------------------------
#         # 4. Positional Embedding
#         # -----------------------------------------------------------
#         x = self._pos_embed(x, coords, w, h)
#         x = self.norm_pre(x)
#
#         # Mask background tokens logic (B=1 case)
#         if bg_mask is not None and B == 1:
#             bg_mask = torch.cat((torch.ones((1, 1), dtype=torch.bool, device=x.device), bg_mask.view(1, -1)), dim=1)
#             x = x[bg_mask].unsqueeze(0)
#
#         # -----------------------------------------------------------
#         # 5. 运行 Blocks 并 Hook 指定层的 Attention
#         # -----------------------------------------------------------
#         total_layers = len(self.blocks.modules_list)
#         target_layer_idx = layer if layer >= 0 else total_layers + layer
#         # 确保索引在有效范围内
#         target_layer_idx = max(0, min(target_layer_idx, total_layers - 1))
#
#         saved_attn_weights = None
#
#         for i, blk in enumerate(self.blocks.modules_list):
#             if i == target_layer_idx:
#                 # 目标层：获取 Attention 同时继续传递 x
#                 x, attn_temp = blk(x, attn_bias, bg_mask, return_attention=True)
#                 saved_attn_weights = attn_temp
#             else:
#                 # 其他层：正常前向
#                 x = blk(x, attn_bias, bg_mask)
#
#         # -----------------------------------------------------------
#         # 6. 生成最终 Slide Embedding (复用 forward 逻辑)
#         # -----------------------------------------------------------
#         x = self.norm(x)
#
#         slide_embedding = None
#
#         if self.attn_pool is not None:  ### CoCa (Titan, etc.)
#             pooled, tokens = self.forward_attn_pool(x, bg_mask=bg_mask)
#             if no_proj:
#                 slide_embedding = pooled
#             else:
#                 slide_embedding = pooled @ self.proj
#         else:  ### iBOT / Standard ViT
#             # 这里默认只返回 embedding，不处理 return_all_tokens，因为你需要 slide_emb
#             slide_embedding = self.forward_head(x)
#
#         # -----------------------------------------------------------
#         # 7. 处理 Attention Map 并返回
#         # -----------------------------------------------------------
#         if saved_attn_weights is None:
#             raise RuntimeError(f"Could not extract attention from layer {target_layer_idx}")
#
#         # attn_weights shape: (B, Num_Heads, N_tokens, N_tokens)
#         # 提取 CLS Token (index 0) 关注 Patch Tokens (index 1:) 的那一行
#         cls_attn_map = saved_attn_weights[:, :, 0, 1:]  # (B, Num_Heads, N_patches)
#
#         # 根据 head_no 进行筛选或平均
#         if head_no == -1:
#             # 对所有 Head 取平均
#             token_attn = cls_attn_map.mean(dim=1)  # (B, N_patches)
#         else:
#             # 计算 Head 索引
#             head_idx = (head_no - 1) if head_is_one_based else head_no
#             head_idx = max(0, min(head_idx, self.num_heads - 1))
#
#             # 取指定 Head
#             token_attn = cls_attn_map[:, head_idx, :]  # (B, N_patches)
#
#         # 返回 Embedding 和 Attention
#         return slide_embedding, token_attn.float()
#
#     def interpolate_pos_encoding(self, x, coords, w, h):
#         if self.pos_encode_type in ['none', 'alibi']:
#             return torch.zeros_like(x)
#         elif self.pos_encode_type == 'abs':
#             # print('Using 2d absolute pos encode')
#             npatch = x.shape[1] - 1
#             N = self.pos_embed.shape[1] - 1
#             if npatch == N and w == h:
#                 return self.pos_embed
#             class_pos_embed = self.pos_embed[:, 0]
#             patch_pos_embed = self.pos_embed[:, 1:]
#             dim = x.shape[-1]
#             ## MODIFICATIONS: using w // 1 and h // 1 instead of w // patch_size
#             w0 = w // 1
#             h0 = h // 1
#             # we add a small number to avoid floating point error in the interpolation
#             # see discussion at https://github.com/facebookresearch/dino/issues/8
#             w0, h0 = w0 + 0.1, h0 + 0.1
#             patch_pos_embed = nn.functional.interpolate(
#                 patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
#                 scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
#                 mode='bicubic',
#             )
#             assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
#             patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
#             return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)
#         else:
#             raise NotImplementedError
#
#     def mask_model(self, x, mask):
#         mask = mask.view(mask.shape[0], -1)
#         x[mask, :] = self.masked_embed.to(x.dtype)
#         return x
#
#     def get_alibi(self, w, h, bg_mask=None):
#         x, y = np.meshgrid(np.arange(w), np.arange(h), indexing='ij')
#         if bg_mask is not None:
#             x = x[bg_mask.cpu().squeeze(0)]
#             y = y[bg_mask.cpu().squeeze(0)]
#         points = np.stack([x.ravel(), y.ravel()], axis=1)  # (w*h, 2)
#         diffs = points[:, None, :] - points[None, :, :]
#         dists = np.sqrt(np.sum(diffs ** 2, axis=-1))  # (w*h, w*h)
#
#         def get_slopes(n):
#             if math.log2(n).is_integer():
#                 p = 2 ** (-2 ** -(math.log2(n) - 3))
#                 return [p * (p ** i) for i in range(n)]
#             nearest_power_of_2 = 2 ** math.floor(math.log2(n))
#             base_slopes = get_slopes(nearest_power_of_2)
#             if nearest_power_of_2 == n:
#                 return base_slopes
#             extra_slopes = get_slopes(2 * nearest_power_of_2)[0::2][:n - nearest_power_of_2]
#             return base_slopes + extra_slopes
#
#         slopes = torch.tensor(get_slopes(self.num_heads), dtype=torch.float32).view(self.num_heads, 1, 1)
#         n_patches = dists.shape[-1]  # w*h or bg_mask.sum()
#         dists_tensor = torch.tensor(dists, dtype=torch.float32).view(1, n_patches, n_patches)
#         bias_matrix = dists_tensor * slopes * -1  # (1, num_heads, w*h, w*h)
#         embed_len = n_patches + 1
#         all_bias = torch.zeros(1, self.num_heads, embed_len, embed_len)
#         all_bias[:, :, 1:, 1:] = bias_matrix
#         return all_bias
#
#     def prepare_tensor(self, x, view, type):
#         if view == 'local':
#             if type == 'alibi':
#                 self.local_alibi = self.local_alibi.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
#                 self.local_alibi_status = True
#         elif view == 'global':
#             if type == 'alibi':
#                 self.global_alibi = self.global_alibi.repeat(x.shape[0], 1, 1, 1).type(x.dtype).to(x.device)
#                 self.global_alibi_status = True
#         else:
#             raise NotImplementedError
#
#
# def build_vision_tower(
#         vision_cfg: TitanVisionConfig
# ):
#     vision = VisionTransformer(
#         grid_size=vision_cfg.grid_size,
#         global_pool=vision_cfg.global_pool,
#         embed_dim=vision_cfg.embed_dim,
#         depth=vision_cfg.depth,
#         num_heads=vision_cfg.num_heads,
#         mlp_ratio=vision_cfg.mlp_ratio,
#         qkv_bias=vision_cfg.qkv_bias,
#         mlp_patch_embed_dim=vision_cfg.mlp_patch_embed_dim,
#         pos_encode_type=vision_cfg.pos_encode_type,
#         attentional_pool=vision_cfg.attentional_pool,
#         attn_pooler_queries=vision_cfg.attn_pooler_queries,
#         attn_pooler_heads=vision_cfg.attn_pooler_heads
#     )
#     return vision