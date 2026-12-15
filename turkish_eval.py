"""Türkçe doğrulama metninde bayt başına bit sayısını ve devam seçme doğruluğunu ölçer."""

import hashlib
import argparse
import glob
import math
import os
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from hellaswag import add_model_args, evaluate, output_path, report, metadata
from utils import EOT, autocast, enc, load_model, pick_device, write_json


def load_val_tokens(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "val_*.npy")))
    if not paths:
        raise SystemExit(f"{data_dir} içinde val parçası yok; önce prepare_data.py çalıştır")
    return np.concatenate([np.load(f) for f in paths])


@torch.no_grad()
def bits_per_byte(model, tokens, device, dtype, batch_size=4, max_batches=None):
    """Belge ayraçlarının kaybı ve baytları hesaba girmez."""
    if len(tokens) < 2 or batch_size < 1:
        raise ValueError("Doğrulama metni çok kısa veya batch boyutu geçersiz")
    T = min(1024, model.config.block_size, len(tokens) - 1)
    starts = list(range(0, len(tokens) - 1, T))
    if max_batches is not None:
        starts = starts[:batch_size * max_batches]
    n_bytes = torch.tensor([0 if t == EOT else len(enc.decode_single_token_bytes(t))
                            for t in range(enc.n_vocab)], device=device)
    nats, total_bytes = 0.0, 0
    for i in range(0, len(starts), batch_size):
        current = starts[i:i + batch_size]
        rows = np.full((len(current), T + 1), EOT, dtype=np.int64)
        for j, start in enumerate(current):
            part = tokens[start:start + T + 1]
            rows[j, :len(part)] = part
        rows = torch.from_numpy(rows).to(device)
        x, y = rows[:, :-1], rows[:, 1:]
        keep = y != EOT
        if not keep.any():
            continue
        with autocast(device, dtype):
            logits, _ = model(x, positions=keep)
        nats += F.cross_entropy(logits[:, :enc.n_vocab].float(), y[keep], reduction="sum").item()
        total_bytes += n_bytes[y[keep]].sum().item()
        del logits
    if total_bytes == 0:
        raise ValueError("Puanlanabilecek metin bulunamadı")
    return nats / math.log(2) / total_bytes


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    return re.split(r"(?<=[.!?…])\s+(?=[A-ZÇĞİÖŞÜ\"“'])", text)


def build_choice_set(tokens, limit, seed=1337):
    """Val belgelerinden, belge başına en çok bir soru olmak üzere HellaSwag biçiminde sorular."""
    rng = random.Random(seed)
    cuts = np.flatnonzero(tokens == EOT)
    examples = []
    # İlk EOT'den öncesi ve sonuncudan sonrası yarım belge olabilir; kullanma.
    for a, b in zip(cuts[:-1], cuts[1:]):
        sents = split_sentences(enc.decode(tokens[a + 1 : b].tolist()))
        good = [40 <= len(s) <= 250 for s in sents]
        candidates = []
        for i in range(len(sents) - 3):
            if all(good[i : i + 4]):
                later = {s for s, ok in zip(sents[i + 5 :], good[i + 5 :]) if ok} - set(sents[i : i + 4])
                if len(later) >= 3:
                    candidates.append((i, later))
        if not candidates:
            continue
        i, pool = rng.choice(candidates)
        ctx, answer = sents[i : i + 3], sents[i + 3]
        endings = rng.sample(sorted(pool), 3)
        label = rng.randrange(4)
        endings.insert(label, answer)
        examples.append({"ctx": " ".join(ctx), "endings": endings, "label": label})
        if len(examples) == limit:
            break
    return examples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    p.add_argument("--data", default="data/turkce")
    p.add_argument("--bpb-tokens", type=int, default=65536, help="Bayt başına bit hesabında taranacak hedef sayısı")
    p.add_argument("--limit", type=int, default=200, help="en çok kaç soru üretilsin")
    args = p.parse_args()

    if min(args.batch_size, args.limit, args.bpb_tokens) < 1:
        p.error("Soru sayısı, token sayısı ve batch boyutu pozitif olmalı")
    if args.hf_dir and not args.hf:
        p.error("--hf-dir için --hf gerekli")
    device = pick_device(args.device)
    dtype = torch.float32
    model, name = load_model(args.ckpt, args.hf, device, args.hf_dir)
    tokens = load_val_tokens(args.data)

    prefix = tokens[:args.bpb_tokens + 1]
    result = {**metadata(model, name, args), "data": args.data,
              "bpb_sha256": hashlib.sha256(prefix.tobytes()).hexdigest(),
              "bpb_targets": int(np.count_nonzero(prefix[1:] != EOT)),
              "bpb_block": min(1024, model.config.block_size, len(prefix) - 1),
              "bits_per_byte": bits_per_byte(model, prefix, device, dtype, args.batch_size)}
    examples = build_choice_set(tokens, args.limit)
    if examples:
        result.update(evaluate(model, examples, device, dtype, args.batch_size))
        report(name, result)
        print("\nörnek soru:", examples[0]["ctx"])
        for i, e in enumerate(examples[0]["endings"]):
            print(f"  {'*' if i == examples[0]['label'] else ' '} {e}")
    else:
        print("val metninde yeterince uzun belge yok; devamı seçme testi atlandı")
    print(f"\nbits-per-byte: {result['bits_per_byte']:.3f}")
    write_json(result, output_path(args, "turkish_eval"))


if __name__ == "__main__":
    main()
