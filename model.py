"""GPT-2 modeli.

Modül isimleri OpenAI/Hugging Face GPT-2 ile birebir aynı tutuldu; böylece
`GPT.from_pretrained("gpt2")` ağırlıkları isim isim kopyalayabiliyor.
"""

import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024   # en uzun bağlam
    vocab_size: int = 50257  # 50.000 BPE birleştirme + 256 bayt + <|endoftext|>
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


# Eğitim için hazır boyutlar. "gpt2" 124M'lik asıl model; "tiny" yalnızca kodun
# uçtan uca çalıştığını CPU'da / laptopta dakikalar içinde görmek için.
# vocab_size 50304: 50257'den büyük, 128'in katı olan ilk sayı (GPU'da daha hızlı).
MODEL_PRESETS = {
    "tiny": dict(block_size=1024, vocab_size=50304, n_layer=4, n_head=4, n_embd=128),
    "small": dict(block_size=1024, vocab_size=50304, n_layer=6, n_head=6, n_embd=384),
    "gpt2": dict(block_size=1024, vocab_size=50304, n_layer=12, n_head=12, n_embd=768),
}

PRETRAINED = {
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768),          # 124M
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M
    "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),   # 774M
    "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),      # 1558M
}


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)  # q, k, v tek matriste
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.RESIDUAL_PROJ = True

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_size)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")  # GPT-2 tanh yaklaşımını kullanıyor
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.RESIDUAL_PROJ = True

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight sharing
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_PROJ", False):
                # Her blok residual yola 2 kez toplama yapar. 2*n_layer bağımsız terimin
                # toplamında varyans büyümesin diye std 1/sqrt(2*n_layer) ile küçültülür.
                std *= (2 * self.config.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, *, positions=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"dizi uzunluğu {T} > block_size {self.config.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        # Örnekleme ve şık puanlamada yalnızca gerekli konumları sözlüğe yansıt.
        if positions is not None:
            if targets is not None:
                raise ValueError("positions yalnızca çıkarımda kullanılabilir")
            x = x[positions]
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # paylaşılan matris bir kez sayılır

    def configure_optimizer(self, weight_decay, lr, device_type):
        # Weight decay yalnızca matrislere (Linear + Embedding); bias ve LayerNorm'a değil.
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        fused = device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if fused else {}
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, **extra)

    @classmethod
    def from_pretrained(cls, name, local_dir=None):
        """OpenAI'ın GPT-2 ağırlıklarını Hugging Face üzerinden bu modele yükler."""
        assert name in PRETRAINED, f"bilinmeyen model: {name}"
        from transformers import GPT2LMHeadModel

        return cls.from_hf(GPT2LMHeadModel.from_pretrained(local_dir or f"openai-community/{name}", use_safetensors=True),
                           GPTConfig(block_size=1024, vocab_size=50257, **PRETRAINED[name]))

    @classmethod
    def from_hf(cls, hf_model, config):
        model = cls(config)
        sd, sd_hf = model.state_dict(), hf_model.state_dict()
        # OpenAI bu katmanlarda Conv1D kullanmış; Linear'a göre ağırlık matrisi devrik.
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        with torch.no_grad():
            for key, param in sd.items():
                source = sd_hf[key].t() if key.endswith(transposed) else sd_hf[key]
                assert source.shape == param.shape, f"{key}: {tuple(source.shape)} != {tuple(param.shape)}"
                param.copy_(source)
        return model
