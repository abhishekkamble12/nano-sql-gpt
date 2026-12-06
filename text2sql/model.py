"""Decoder-only transformer and greedy decoding with optional KV caching."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F


KVCache: TypeAlias = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class ModelConfig:
    vocab_size: int
    context_length: int = 384
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    architecture: str = "modern"

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.context_length < 1 or self.d_model < 1 or self.n_layers < 1:
            raise ValueError("context_length, d_model, and n_layers must be positive")
        if self.n_heads < 1 or self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.architecture not in {"modern", "gpt2"}:
            raise ValueError("architecture must be 'modern' or 'gpt2'")
        if self.architecture == "modern" and (self.d_model // self.n_heads) % 2:
            raise ValueError("modern architecture requires an even attention head dimension")

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight


def _rope_tables(context_length: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    angles = torch.outer(
        torch.arange(context_length).float(),
        1.0 / 10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim),
    )
    return angles.cos(), angles.sin()


def _apply_rope(
    x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    first, second = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (first * cosine - second * sine, first * sine + second * cosine), dim=-1
    ).flatten(-2)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.use_rope = config.architecture == "modern"
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, width = x.shape
        q, k, v = (
            self.qkv(x)
            .view(batch, length, 3, self.n_heads, width // self.n_heads)
            .permute(2, 0, 3, 1, 4)
        )
        if self.use_rope:
            q = _apply_rope(q, cosine, sine)
            k = _apply_rope(k, cosine, sine)

        past_length = 0
        if past is not None:
            past_length = past[0].shape[2]
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)

        if past_length:
            query_positions = past_length + torch.arange(length, device=x.device)
            key_positions = torch.arange(k.shape[2], device=x.device)
            mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        output = attended.transpose(1, 2).reshape(batch, length, width)
        return self.output(output), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        hidden = max(64, (8 * width // 3 // 64) * 64)
        self.gate = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.value(x))


class GELUMLP(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        modern = config.architecture == "modern"
        norm = RMSNorm if modern else nn.LayerNorm
        self.norm_attention = norm(config.d_model)
        self.norm_mlp = norm(config.d_model)
        self.attention = Attention(config)
        self.mlp = SwiGLU(config.d_model) if modern else GELUMLP(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attention, cache = self.attention(self.norm_attention(x), cosine, sine, past)
        x = x + attention
        return x + self.mlp(self.norm_mlp(x)), cache


class Text2SQLModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = (
            nn.Embedding(config.context_length, config.d_model)
            if config.architecture == "gpt2"
            else None
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        norm = RMSNorm if config.architecture == "modern" else nn.LayerNorm
        self.final_norm = norm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        cosine, sine = _rope_tables(config.context_length, config.d_model // config.n_heads)
        self.register_buffer("rope_cosine", cosine, persistent=False)
        self.register_buffer("rope_sine", sine, persistent=False)
        self.apply(self._initialize)
        for name, parameter in self.named_parameters():
            if name.endswith(("output.weight", "down.weight")):
                nn.init.normal_(
                    parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers)
                )

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, past: KVCache | None = None, position: int = 0
    ) -> tuple[torch.Tensor, KVCache]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        length = input_ids.shape[1]
        if position < 0 or position + length > self.config.context_length:
            raise ValueError("input exceeds the configured context length")
        if past is not None and len(past) != len(self.blocks):
            raise ValueError("past cache must contain one key/value pair per layer")

        x = self.embedding(input_ids)
        if self.position_embedding is not None:
            positions = torch.arange(position, position + length, device=input_ids.device)
            x = x + self.position_embedding(positions)
        cosine = self.rope_cosine[position : position + length]
        sine = self.rope_sine[position : position + length]

        new_cache: KVCache = []
        for index, block in enumerate(self.blocks):
            layer_past = None if past is None else past[index]
            x, key_value = block(x, cosine, sine, layer_past)
            new_cache.append(key_value)
        return self.lm_head(self.final_norm(x)), new_cache


@torch.no_grad()
def generate(
    model: Text2SQLModel,
    prompt_ids: list[int],
    eos_id: int,
    max_new_tokens: int = 160,
    cached: bool = True,
) -> list[int]:
    """Greedily decode token IDs, optionally reusing per-layer key/value tensors."""
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if len(prompt_ids) > model.config.context_length:
        raise ValueError("prompt exceeds the configured context length")

    device = next(model.parameters()).device
    budget = min(max_new_tokens, model.config.context_length - len(prompt_ids))
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output: list[int] = []
    was_training = model.training
    model.eval()
    try:
        if cached:
            logits, past = model(tokens)
            position = tokens.shape[1]
            for _ in range(budget):
                next_token = int(logits[0, -1].argmax().item())
                if next_token == eos_id:
                    break
                output.append(next_token)
                next_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
                logits, past = model(next_ids, past=past, position=position)
                position += 1
        else:
            for _ in range(budget):
                logits, _ = model(tokens)
                next_token = int(logits[0, -1].argmax().item())
                if next_token == eos_id:
                    break
                output.append(next_token)
                next_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
                tokens = torch.cat((tokens, next_ids), dim=1)
    finally:
        model.train(was_training)
    return output
