"""RSDR backbone and checkpoint I/O, adapted from Zehong-Ma/DeCo.

Module/parameter names are retained for compatibility with the published weights.
"""
import math
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.nn.functional import scaled_dot_product_attention as attention
from torch.utils.checkpoint import checkpoint



def precompute_freqs_cis_ex2d(dim: int, height: int, width: int, theta: float=10000.0, scale=1.0):
    if isinstance(scale, float):
        scale = (scale, scale)
    x_pos = torch.linspace(0, height * scale[0], width)
    y_pos = torch.linspace(0, width * scale[1], height)
    y_pos, x_pos = torch.meshgrid(y_pos, x_pos, indexing='ij')
    y_pos = y_pos.reshape(-1)
    x_pos = x_pos.reshape(-1)
    freqs = 1.0 / theta ** (torch.arange(0, dim, 4)[:dim // 4].float() / dim)
    x_freqs = torch.outer(x_pos, freqs).float()
    y_freqs = torch.outer(y_pos, freqs).float()
    x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
    y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
    freqs_cis = torch.cat([x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1)
    freqs_cis = freqs_cis.reshape(height * width, -1)
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs_cis = freqs_cis[None, None, :, :]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return (xq_out.type_as(xq), xk_out.type_as(xk))

precompute_freqs_cis_2d = precompute_freqs_cis_ex2d

class TimestepEmbedder(nn.Module):

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(), nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)
        args = t[..., None].float() * freqs[None, ...]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(t.dtype)

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class Embed(nn.Module):

    def __init__(self, in_chans: int=3, embed_dim: int=768, norm_layer=None, bias: bool=True):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Linear(in_chans, embed_dim, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x

class _SwiGLU(nn.Module):

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(torch.nn.functional.silu(x1) * x2)

FeedForward = _SwiGLU

class _RMSNorm(nn.Module):

    def __init__(self, hidden_size, eps=1e-06):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)

Norm = _RMSNorm

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class Attention(nn.Module):

    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, attn_drop: float=0.0, proj_drop: float=0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkv_x = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.kv_y = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = Norm(self.head_dim)
        self.k_norm = Norm(self.head_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, y, pos) -> torch.Tensor:
        B, N, C = x.shape
        qkv_x = self.qkv_x(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, kx, vx = (qkv_x[0], qkv_x[1], qkv_x[2])
        q = self.q_norm(q.contiguous())
        kx = self.k_norm(kx.contiguous())
        q, kx = apply_rotary_emb(q, kx, freqs_cis=pos)
        kv_y = self.kv_y(y).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        ky, vy = (kv_y[0], kv_y[1])
        ky = self.k_norm(ky.contiguous())
        k = torch.cat([kx, ky], dim=2)
        v = torch.cat([vx, vy], dim=2)
        q = q.view(B, self.num_heads, -1, C // self.num_heads)
        k = k.view(B, self.num_heads, -1, C // self.num_heads).contiguous()
        v = v.view(B, self.num_heads, -1, C // self.num_heads).contiguous()
        x = attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class FlattenDiTBlock(nn.Module):

    def __init__(self, hidden_size, groups, mlp_ratio=4):
        super().__init__()
        self.norm1 = Norm(hidden_size, eps=1e-06)
        self.attn = Attention(hidden_size, num_heads=groups, qkv_bias=False)
        self.norm2 = Norm(hidden_size, eps=1e-06)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = FeedForward(hidden_size, mlp_hidden_dim)
        self.adaLN_modulation = nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x, y, c, pos):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), y, pos)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class NerfEmbedder(nn.Module):

    def __init__(self, in_channels, hidden_size_input, max_freqs):
        super().__init__()
        self.max_freqs = max_freqs
        self.hidden_size_input = hidden_size_input
        self.embedder = nn.Sequential(nn.Linear(in_channels + max_freqs ** 2, hidden_size_input, bias=True))

    @lru_cache
    def fetch_pos(self, patch_size, device, dtype):
        pos = precompute_freqs_cis_2d(self.max_freqs ** 2 * 2, patch_size, patch_size)
        pos = pos[None, :, :].to(device=device, dtype=dtype)
        return pos

    def forward(self, inputs):
        B, P2, C = inputs.shape
        patch_size = int(P2 ** 0.5)
        device = inputs.device
        dtype = inputs.dtype
        dct = self.fetch_pos(patch_size, device, dtype)
        dct = dct.repeat(B, 1, 1)
        inputs = torch.cat([inputs, dct], dim=-1)
        inputs = self.embedder(inputs)
        return inputs

class TextRefineAttention(nn.Module):

    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, attn_drop: float=0.0, proj_drop: float=0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = Norm(self.head_dim)
        self.k_norm = Norm(self.head_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv_x = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = (qkv_x[0], qkv_x[1], qkv_x[2])
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.view(B, self.num_heads, -1, C // self.num_heads)
        k = k.view(B, self.num_heads, -1, C // self.num_heads).contiguous()
        v = v.view(B, self.num_heads, -1, C // self.num_heads).contiguous()
        x = attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class TextRefineBlock(nn.Module):

    def __init__(self, hidden_size, groups, mlp_ratio=4):
        super().__init__()
        self.norm1 = Norm(hidden_size, eps=1e-06)
        self.attn = TextRefineAttention(hidden_size, num_heads=groups, qkv_bias=False)
        self.norm2 = Norm(hidden_size, eps=1e-06)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = FeedForward(hidden_size, mlp_hidden_dim)
        self.adaLN_modulation = nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.in_ln = nn.LayerNorm(channels, eps=1e-06)
        self.mlp = nn.Sequential(nn.Linear(channels, channels, bias=True), nn.SiLU(), nn.Linear(channels, channels, bias=True))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 3 * channels, bias=True))

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h

class FinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """

    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-06)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def forward(self, x):
        x = self.norm_final(x)
        x = self.linear(x)
        return x

class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param z_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(self, in_channels, model_channels, out_channels, z_channels, num_res_blocks, patch_size, grad_checkpointing=False):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing
        self.patch_size = patch_size
        self.cond_embed = nn.Linear(z_channels, patch_size ** 2 * model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(model_channels))
        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)
        self.initialize_weights()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, c):
        """
        Apply the model to an input batch.
        :param x: an [N x C] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C] Tensor of outputs.
        """
        x = self.input_proj(x)
        c = self.cond_embed(c)
        y = c.reshape(c.shape[0], self.patch_size ** 2, -1)
        if self.grad_checkpointing and (not torch.jit.is_scripting()):
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)
        return self.final_layer(x)

class PixNerDiT(nn.Module):

    def __init__(self, in_channels=4, num_groups=12, hidden_size=1152, decoder_hidden_size=64, num_encoder_blocks=18, num_decoder_blocks=4, num_text_blocks=4, patch_size=2, txt_embed_dim=1024, txt_max_length=100, weight_path=None, load_ema=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.hidden_size = hidden_size
        self.num_groups = num_groups
        self.decoder_hidden_size = decoder_hidden_size
        self.num_encoder_blocks = num_encoder_blocks
        self.num_decoder_blocks = num_decoder_blocks
        self.num_blocks = self.num_encoder_blocks + self.num_decoder_blocks
        self.num_text_blocks = num_text_blocks
        self.patch_size = patch_size
        self.txt_embed_dim = txt_embed_dim
        self.txt_max_length = txt_max_length
        self.s_embedder = Embed(in_channels * patch_size ** 2, hidden_size, bias=True)
        self.x_embedder = NerfEmbedder(in_channels, decoder_hidden_size, max_freqs=8)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = Embed(txt_embed_dim, hidden_size, bias=True, norm_layer=Norm)
        self.y_pos_embedding = torch.nn.Parameter(torch.randn(1, txt_max_length, hidden_size), requires_grad=True)
        self.blocks = nn.ModuleList([FlattenDiTBlock(self.hidden_size, self.num_groups) for _ in range(self.num_encoder_blocks)])
        self.dec_net = SimpleMLPAdaLN(in_channels=self.decoder_hidden_size, model_channels=self.decoder_hidden_size, out_channels=self.in_channels, z_channels=self.hidden_size, num_res_blocks=self.num_decoder_blocks, patch_size=self.patch_size, grad_checkpointing=False)
        self.text_refine_blocks = nn.ModuleList([TextRefineBlock(self.hidden_size, self.num_groups) for _ in range(self.num_text_blocks)])
        self.initialize_weights()
        self.precompute_pos = dict()
        self.weight_path = weight_path
        self.load_ema = load_ema

    def fetch_pos(self, height, width, device):
        if (height, width) in self.precompute_pos:
            return self.precompute_pos[height, width].to(device)
        else:
            pos = precompute_freqs_cis_2d(self.hidden_size // self.num_groups, height, width).to(device)
            self.precompute_pos[height, width] = pos
            return pos

    def initialize_weights(self):
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def forward(self, x, t, y, x_ref=None):
        B, _, H, W = x.shape
        x_encoder = x_ref if x_ref is not None else x
        x_enc_unfold = torch.nn.functional.unfold(x_encoder, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        xpos = self.fetch_pos(H // self.patch_size, W // self.patch_size, x_encoder.device)
        ypos = self.y_pos_embedding
        t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)
        y_emb = self.y_embedder(y).view(B, -1, self.hidden_size) + ypos.to(y.dtype)
        condition = nn.functional.silu(t_emb)
        for i, block in enumerate(self.text_refine_blocks):
            y_emb = block(y_emb, condition)
        s = self.s_embedder(x_enc_unfold)
        for i in range(self.num_encoder_blocks):
            s = self.blocks[i](s, y_emb, condition, xpos)
        s = torch.nn.functional.silu(t_emb + s)
        batch_size, length, _ = s.shape
        x_dec_unfold = torch.nn.functional.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        x_dec = x_dec_unfold.reshape(batch_size * length, self.in_channels, self.patch_size ** 2)
        x_dec = x_dec.transpose(1, 2)
        s = s.view(batch_size * length, self.hidden_size)
        x_dec = self.x_embedder(x_dec)
        x_dec = self.dec_net(x_dec, s)
        x_dec = x_dec.transpose(1, 2)
        x_dec = x_dec.reshape(batch_size, length, -1)
        x_out = torch.nn.functional.fold(x_dec.transpose(1, 2).contiguous(), (H, W), kernel_size=self.patch_size, stride=self.patch_size)
        return x_out


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


def load_model(base_path, device, dtype=torch.float32):
    """Load the DeCo non-EMA backbone without a second copy or a YAML config."""
    weights = torch.load(base_path, map_location='cpu', weights_only=True, mmap=True)
    weights = weights.get('state_dict', weights)
    state = {k.removeprefix('denoiser.'): v for k, v in weights.items() if k.startswith('denoiser.')}
    if not state:
        raise ValueError('Expected a DeCo checkpoint with denoiser.* tensors')
    width = state['y_pos_embedding'].shape[-1]
    decoder_width = state['dec_net.input_proj.weight'].shape[0]
    def block_count(prefix):
        return max(int(k.split('.')[len(prefix.split('.'))])
                   for k in state if k.startswith(prefix + '.')) + 1
    # DeCo uses 64 channels per attention head. The q_norm tensor records this.
    head_width = state['blocks.0.attn.q_norm.weight'].numel()
    config = dict(
        in_channels=state['dec_net.final_layer.linear.weight'].shape[0],
        hidden_size=width, num_groups=width // head_width,
        decoder_hidden_size=decoder_width,
        num_encoder_blocks=block_count('blocks'),
        num_decoder_blocks=block_count('dec_net.res_blocks'),
        num_text_blocks=block_count('text_refine_blocks'),
        patch_size=math.isqrt(state['dec_net.cond_embed.weight'].shape[0] // decoder_width),
        txt_embed_dim=state['y_embedder.proj.weight'].shape[1],
        txt_max_length=state['y_pos_embedding'].shape[1],
    )
    with torch.device('meta'):
        model = PixNerDiT(**config)
    model.load_state_dict(state, strict=True, assign=True)
    # clone() on CPU keeps training updates from modifying mmap-backed tensors.
    if device.type == 'cpu':
        for parameter in model.parameters():
            parameter.data = parameter.data.to(dtype=dtype).clone()
    return model.to(device=device, dtype=dtype).eval()


def adapter_parameters(model):
    return {name: value for name, value in model.named_parameters()
            if name.startswith('dec_net.') and '.adaLN_modulation.' in name}


def adapter_state(model):
    return {'denoiser.' + name: value.detach().cpu().clone()
            for name, value in adapter_parameters(model).items()}


def load_adapter(model, path):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    weights = weights.get('state_dict', weights)
    state = {name.removeprefix('denoiser.'): value for name, value in weights.items()}
    if set(state) != set(adapter_parameters(model)):
        raise ValueError('Adapter must contain exactly the decoder AdaLN weights')
    model.load_state_dict(state, strict=False)


class TextEncoder(nn.Module):
    """Frozen Qwen3 features with the original padding/truncation convention."""
    def __init__(self, path, embed_dim, max_length, device, dtype):
        super().__init__()
        from transformers import Qwen3Model, Qwen2Tokenizer
        self.tokenizer = Qwen2Tokenizer.from_pretrained(path, padding_side='right', local_files_only=True)
        self.model = Qwen3Model.from_pretrained(path, dtype=dtype, local_files_only=True)
        self.model.requires_grad_(False).eval().to(device)
        self.embed_dim = embed_dim
        self.max_length = max_length

    @torch.no_grad()
    def forward(self, prompts):
        tokens = self.tokenizer(prompts, truncation=True, max_length=self.max_length,
                                padding='max_length', return_tensors='pt')
        device = next(self.model.parameters()).device
        with autocast(device):
            features = self.model(input_ids=tokens.input_ids.to(device),
                                  attention_mask=tokens.attention_mask.to(device)).last_hidden_state
        if features.shape[-1] < self.embed_dim:
            features = nn.functional.pad(features, (0, self.embed_dim - features.shape[-1]))
        features = features[..., :self.embed_dim]
        return features.to(torch.bfloat16) if device.type == 'cuda' else features.float()
