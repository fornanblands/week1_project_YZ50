"""Eğitim ve değerlendirmenin ortak kullandığı küçük yardımcılar."""

import contextlib
import json
import os
import sys

import tiktoken
import torch

from model import GPT, GPTConfig

# Windows konsolu/yönlendirilmiş çıktı UTF-8 değilse Türkçe karakter basarken çökmesin.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # <|endoftext|> = 50256


def pick_device(requested="auto"):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_type_of(device):
    return device.split(":")[0]


def pick_dtype(device):
    """Donanımın gerçekten hızlandırdığı en küçük tip.

    bfloat16 Ampere (A100, L4, RTX 30xx, compute capability 8.0) ve sonrasında var.
    Colab'daki T4 daha eski (Turing, 7.5): orada float16 kullanılır; float16'nın sayı
    aralığı dar olduğu için eğitim ayrıca GradScaler ister (bkz. train.py).
    """
    if device_type_of(device) != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast(device, dtype):
    if dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type_of(device), dtype=dtype)


def device_name(device):
    if device_type_of(device) == "cuda":
        return torch.cuda.get_device_name(device)
    return {"mps": "Apple GPU (MPS)", "cpu": "CPU"}.get(device_type_of(device), device)


def save_atomic(obj, path):
    """Yarıda kesilen kayıt eski checkpoint'i bozmasın: önce geçici dosya, sonra taşı."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model(ckpt=None, hf=None, device="cpu", hf_dir=None):
    """Ya kendi checkpoint'imizi ya OpenAI ağırlıklarını yükler -> (model, isim)."""
    if hf:
        model, name = GPT.from_pretrained(hf, hf_dir), f"OpenAI {hf}"
    else:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**state["config"]))
        model.load_state_dict(state["model"])
        model.run_id = state.get("run_id")
        model.step = state["step"]
        name = f"{ckpt} (adım {state['step']})"
    return model.to(device).eval(), name


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
