"""HellaSwag doğrulama sorularında dört devam seçeneğini puanlar."""

import argparse
import hashlib
import itertools
import json
import os

import torch
from torch.nn import functional as F
from tqdm import tqdm

from utils import autocast, enc, load_model, pick_device, write_json

IGNORE = -100


def load_examples(path=None, limit=None):
    if path:
        with open(path, encoding="utf-8") as f:
            rows = list(itertools.islice((json.loads(line) for line in f if line.strip()), limit))
    else:
        from datasets import load_dataset
        rows = load_dataset("Rowan/hellaswag", split="validation")
    return [{"ctx": r["ctx"], "endings": list(r["endings"]), "label": int(r["label"])}
            for r in itertools.islice(rows, limit)]


def question_hash(examples):
    # Sıra, seçenekler ve doğru cevaplar da aynı olmalı.
    raw = json.dumps(examples, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def encode_choice(ctx, ending, max_len):
    """Hedefin ilk geçerli konumu, bağlamın son token'ına karşılık gelir."""
    if not ctx.strip() or not ending.strip():
        raise ValueError("Bağlam ve devam metni boş olamaz")
    end = enc.encode_ordinary(" " + ending)
    if len(end) > max_len:
        raise ValueError("Devam metni modelin bağlam sınırını aşıyor")
    prefix = enc.encode_ordinary(ctx)[-(max_len + 1 - len(end)):]
    return prefix + end[:-1], [IGNORE] * (len(prefix) - 1) + end


@torch.no_grad()
def choice_losses(model, examples, device, dtype):
    pairs = [encode_choice(e["ctx"], end, model.config.block_size) for e in examples for end in e["endings"]]
    length = max(len(x) for x, _ in pairs)
    x = torch.tensor([a + [0] * (length - len(a)) for a, _ in pairs], device=device)
    y = torch.tensor([b + [IGNORE] * (length - len(b)) for _, b in pairs], device=device)
    keep = y != IGNORE
    with autocast(device, dtype):
        logits, _ = model(x, positions=keep)
    # 50.257 gerçek token iki modelde de aynı. GPU için eklenen dolgu sütunlarını dışarıda tut.
    losses = F.cross_entropy(logits[:, :enc.n_vocab].float(), y[keep], reduction="none")
    total = torch.zeros_like(y, dtype=losses.dtype).masked_scatter_(keep, losses).sum(1)
    return total.view(len(examples), 4).cpu(), keep.sum(1).view(len(examples), 4).cpu()


def evaluate(model, examples, device, dtype, batch_size=8):
    if not examples or batch_size < 1:
        raise ValueError("En az bir soru ve pozitif batch boyutu gerekli")
    if any(len(e["endings"]) != 4 or e["label"] not in range(4) for e in examples):
        raise ValueError("Her soruda 4 seçenek ve 0 ile 3 arasında bir etiket olmalı")
    labels = torch.tensor([e["label"] for e in examples])
    # Benzer uzunluktaki soruları grupla. Sonuçları tekrar ilk sıraya yerleştir.
    order = sorted(range(len(examples)), key=lambda i:
                   len(examples[i]["ctx"]) + max(map(len, examples[i]["endings"])))
    pred_norm, pred_sum = torch.empty_like(labels), torch.empty_like(labels)
    progress = tqdm(range(0, len(examples), batch_size), unit="batch")
    correct = 0
    for i in progress:
        ids = order[i:i + batch_size]
        total, count = choice_losses(model, [examples[j] for j in ids], device, dtype)
        if not torch.isfinite(total).all():
            raise ValueError("Şık puanı sonlu değil")
        pred_norm[ids] = (total / count).argmin(1)
        pred_sum[ids] = total.argmin(1)
        correct += int((pred_norm[ids] == labels[ids]).sum())
        progress.set_postfix_str(f"doğru {correct}/{i + len(ids)}", refresh=False)
    return {"examples": len(examples), "question_sha256": question_hash(examples),
            "correct": correct, "acc_norm": correct / len(examples),
            "acc": int((pred_sum == labels).sum()) / len(examples),
            "predictions": pred_norm.tolist(), "labels": labels.tolist()}


def report(name, r):
    print(f"{name}  {r['correct']}/{r['examples']} doğru  |  "
          f"acc_norm %{100*r['acc_norm']:.2f}  |  rastgele tahmin %25")


def add_model_args(p):
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--ckpt", help="Eğitim kaydı")
    which.add_argument("--hf", choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"])
    p.add_argument("--hf-dir", help="İsteğe bağlı yerel Hugging Face model dizini")
    p.add_argument("--out", help="Sonucun yazılacağı JSON dosyası")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=4)


def output_path(args, kind):
    if args.out:
        return args.out
    if args.hf:
        return os.path.join("runs", "openai", f"{kind}_{args.hf}.json")
    return os.path.join(os.path.dirname(args.ckpt), f"{kind}.json")


def metadata(model, name, args):
    return {"model": name, "hf": args.hf, "run_id": getattr(model, "run_id", None),
            "step": getattr(model, "step", None), "scoring": "gpt2-50257-mean-continuation-v1"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_model_args(p)
    p.add_argument("--limit", type=int, help="İlk N soru. Belirtilmezse doğrulama kümesinin tamamı.")
    p.add_argument("--data", help="Yerel JSONL kopyası")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit pozitif olmalı")
    if args.hf_dir and not args.hf:
        p.error("--hf-dir, --hf ile birlikte kullanılır")
    examples = load_examples(args.data, args.limit)
    device = pick_device(args.device)
    model, name = load_model(args.ckpt, args.hf, device, args.hf_dir)
    result = evaluate(model, examples, device, torch.float32, args.batch_size)
    report(name, result)
    write_json({**metadata(model, name, args), "data": args.data or "Rowan/hellaswag validation",
                **result}, output_path(args, "hellaswag"))


if __name__ == "__main__":
    main()
