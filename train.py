"""Görev 2 ve 3 - GPT-2'yi belli bir süre eğit; val loss ve örnek metinleri kaydet.

    python train.py --data data/fineweb_edu --out runs/en --minutes 60
    python train.py --data data/fineweb_edu --out runs/en --minutes 60 --resume   # kaldığı yerden

`--minutes` saf eğitim süresidir; val ölçümü, örnek üretme ve kayıt buna dahil değildir.
Çıktılar (--out): log.jsonl, summary.json, ckpt.pt
"""

import argparse
import json
import math
import os
import statistics
import time
import uuid
from pathlib import Path
from dataclasses import asdict

import torch
from torch.nn import functional as F

from dataloader import ShardLoader
from model import GPT, GPTConfig, MODEL_PRESETS
from utils import (autocast, device_name, device_type_of, enc, pick_device, pick_dtype,
                   save_atomic, write_json)


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/fineweb_edu")
    p.add_argument("--out", default="runs/en")
    p.add_argument("--model", default="gpt2", choices=MODEL_PRESETS)
    p.add_argument("--batch-size", type=int, default=4, help="micro-batch; bellek yetmezse düşür")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=8, help="kaç micro-batch'te bir ağırlık güncellenir")
    p.add_argument("--minutes", type=float, default=60.0, help="eğitim süresi bütçesi")
    p.add_argument("--max-steps", type=int, default=None, help="verilirse süre yerine adım sayısı kullanılır")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=100, help="kaç adımda bir val loss + örnek + checkpoint")
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--prompt", default="Hello, I'm a language model,")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-compile", action="store_true", help="torch.compile'ı kapat (yalnızca CUDA'da açık)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    for key in ("batch_size", "seq_len", "grad_accum", "eval_every", "val_batches", "lr", "minutes"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            p.error("--" + key.replace("_", "-") + " pozitif olmalı")
    if args.warmup_steps < 0 or (args.max_steps is not None and args.max_steps < 1):
        p.error("Adım sayısı pozitif, ısınma adımı sıfır ya da pozitif olmalı")
    if not args.prompt.strip():
        p.error("Örnek üretmek için başlangıç metni gerekli")
    if args.weight_decay < 0:
        p.error("--weight-decay negatif olamaz")
    if args.seq_len > MODEL_PRESETS[args.model]["block_size"]:
        p.error("--seq-len modelin block_size değerini aşamaz")
    return args


def lr_at(step, progress, args):
    """Doğrusal warmup x cosine azalma. progress: bütçenin (süre ya da adım) harcanan oranı.

    Karpathy toplam adım sayısını baştan biliyor; biz süreyle sınırlı eğittiğimiz için
    cosine'i geçen süreye bağlıyoruz. Böylece hızın ne olursa olsun lr sonda min'e iner.
    """
    warmup = min(1.0, (step + 1) / max(1, args.warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))  # 1 -> 0
    min_lr = 0.1 * args.lr
    return warmup * (min_lr + cosine * (args.lr - min_lr))


@torch.no_grad()
def estimate_val_loss(model, loader, batches, device, dtype):
    loader.reset()  # her ölçüm aynı token'larda olsun ki sayılar karşılaştırılabilsin
    total = 0.0
    for _ in range(batches):
        x, y = (t.to(device) for t in loader.next_batch())
        with autocast(device, dtype):
            logits, loss = model(x, y)
            del logits
        total += loss.item()
    return total / batches


@torch.no_grad()
def generate(model, prompt, device, dtype, n=2, new_tokens=48, top_k=50, seed=42):
    """Top-k örnekleme. Seed sabit: metindeki değişim zardan değil modelden gelsin."""
    rng = torch.Generator().manual_seed(seed)
    ids = torch.tensor([enc.encode_ordinary(prompt)] * n, device=device)
    for _ in range(new_tokens):
        with autocast(device, dtype):
            logits, _ = model(ids[:, -model.config.block_size :], positions=(slice(None), -1))
        # 50257-50303 arası yalnızca dolgu; tokenizer'da karşılıkları yok, seçilmesinler
        logits = logits[:, :enc.n_vocab].float().cpu()
        top_p, top_i = F.softmax(logits, dim=-1).topk(top_k, dim=-1)
        choice = torch.multinomial(top_p, 1, generator=rng)
        ids = torch.cat([ids, top_i.gather(-1, choice).to(device)], dim=1)
    return [enc.decode(row) for row in ids.tolist()]


def main():
    args = get_args()
    device = pick_device(args.device)
    device_type, dtype = device_type_of(device), pick_dtype(device)
    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "log.jsonl")
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if not args.resume and os.path.exists(ckpt_path):
        raise SystemExit(f"{ckpt_path} zaten var. Sürdürmek için --resume, yeni deney için başka --out ver.")
    if not args.resume and os.path.exists(log_path) and os.path.getsize(log_path):
        raise SystemExit("Bu klasörde eğitim günlüğü var. Yeni bir --out klasörü seç.")

    train_loader = ShardLoader(args.data, "train", args.batch_size, args.seq_len)
    val_loader = ShardLoader(args.data, "val", args.batch_size, args.seq_len)

    meta_path = Path(args.data) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    val_batches = min(args.val_batches, (len(val_loader.tokens) - 1) // (args.batch_size * args.seq_len))
    settings = {k: vars(args)[k] for k in ("data", "model", "batch_size", "seq_len", "grad_accum",
                                         "prompt", "lr", "warmup_steps", "weight_decay", "seed", "val_batches")}
    run_id = uuid.uuid4().hex
    # Ağırlıklar ve veri konumu aynı kayıttan yüklenir.
    state = None
    if args.resume:
        if not os.path.exists(ckpt_path):
            raise SystemExit(f"--resume verildi ama {ckpt_path} yok")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("settings") != settings or state.get("meta") != meta:
            raise SystemExit("Veri veya eğitim ayarları değişmiş. Aynı ayarlarla sürdür ya da yeni --out seç.")
        run_id = state["run_id"]
    raw_model = GPT(GPTConfig(**(state["config"] if state else MODEL_PRESETS[args.model])))
    raw_model.to(device)
    optimizer = raw_model.configure_optimizer(args.weight_decay, args.lr, device_type)
    # float16'da küçük gradyanlar 0'a yuvarlanır; GradScaler loss'u büyütüp sonra geri böler.
    scaler = torch.amp.GradScaler(device_type, enabled=dtype == torch.float16)

    step, tokens_seen, train_seconds, log = 0, 0, 0.0, []
    if state:
        raw_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        train_loader.load_state_dict(state["loader"])
        step, tokens_seen, train_seconds = state["step"], state["tokens_seen"], state["train_seconds"]
        # Checkpoint'ten sonra yazılmış satırlar yeniden üretilecek; logda iki kez yer almasınlar.
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # Kesinti sırasında yarım kalan son satır.
                r = json.loads(line)
                if r["step"] < step:
                    log.append(r)
        del state
        if len([r for r in log if r["type"] == "train"]) != step:
            raise SystemExit("Eğitim günlüğü kayıtla uyuşmuyor. Aynı çalışmanın log.jsonl dosyasını kullan.")
        for old in ("summary.json", "hellaswag.json", "turkish_eval.json", "RESULTS.md", "loss.png"):
            (Path(args.out) / old).unlink(missing_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in log)

    def record(**row):
        log.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Derlenmiş model yalnızca sabit boyutlu eğitim adımında kullanılır. Val, örnekleme ve
    # HellaSwag aynı ağırlıkları paylaşan raw_model ile koşar; değişen dizi boyları yüzünden
    # her seferinde yeniden derleme olmaz.
    use_compile = device_type == "cuda" and not args.no_compile
    model = torch.compile(raw_model) if use_compile else raw_model

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(f"cihaz: {device_name(device)} | tip: {dtype} | compile: {use_compile}")
    print(f"model: {raw_model.num_params() / 1e6:.1f}M parametre | adım başına {tokens_per_step:,} token")

    val_loss = None
    while True:
        progress = step / args.max_steps if args.max_steps else train_seconds / (60 * args.minutes)
        done = progress >= 1.0

        # ---- değerlendirme ----
        if step % args.eval_every == 0 or done:
            raw_model.eval()
            val_loss = estimate_val_loss(raw_model, val_loader, val_batches, device, dtype)
            if not math.isfinite(val_loss):
                raise SystemExit("Doğrulama kaybı sonlu değil. Son sağlam kayıt korundu.")
            samples = generate(raw_model, args.prompt, device, dtype)
            raw_model.train()
            record(type="val", step=step, tokens=tokens_seen, loss=val_loss)
            record(type="sample", step=step, tokens=tokens_seen, texts=samples)
            print(f"--- adım {step} | val loss {val_loss:.4f} | bütçe %{100 * min(1, progress):.0f}")
            for s in samples:
                print(f"    > {s!r}")
            save_atomic({"run_id": run_id, "settings": settings, "meta": meta,
                         "model": raw_model.state_dict(), "config": asdict(raw_model.config),
                         "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                         "loader": train_loader.state_dict(), "step": step,
                         "tokens_seen": tokens_seen, "train_seconds": train_seconds}, ckpt_path)
        if done:
            break

        # ---- bir eğitim adımı ----
        t0 = time.perf_counter()
        lr = lr_at(step, progress, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = torch.zeros((), device=device)
        for _ in range(args.grad_accum):
            x, y = (t.to(device, non_blocking=True) for t in train_loader.next_batch())
            with autocast(device, dtype):
                logits, loss = model(x, y)
                del logits
            # backward gradyanları TOPLAR; büyük batch'in ORTALAMA loss'uyla aynı olsun diye böleriz
            loss = loss / args.grad_accum
            loss_sum += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # clip gerçek gradyan büyüklüğüne uygulansın
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        train_loss, norm = loss_sum.item(), norm.item()
        if device_type == "cuda":
            torch.cuda.synchronize()  # süreyi GPU işini bitirdikten sonra oku
        dt = time.perf_counter() - t0

        if not math.isfinite(train_loss):
            raise SystemExit(f"adım {step}: loss {train_loss}. --lr düşür; son sağlam kayıt: {ckpt_path}")
        train_seconds += dt
        tokens_seen += tokens_per_step
        record(type="train", step=step, tokens=tokens_seen, loss=train_loss, lr=lr,
               norm=norm if math.isfinite(norm) else None, seconds=dt, tok_per_sec=tokens_per_step / dt)
        if step % 10 == 0:
            print(f"adım {step + 1:5d} | loss {train_loss:.4f} | lr {lr:.2e} | norm {norm:.2f} | "
                  f"{dt * 1000:.0f} ms | {tokens_per_step / dt:,.0f} token/s")
        step += 1

    # ---- özet ----
    train_rows = [r for r in log if r["type"] == "train"]
    last = [r["loss"] for r in train_rows[-20:]]
    summary = {
        "run_id": run_id, "dataset": meta, "settings": settings, "torch": str(torch.__version__),
        "val_targets": val_batches * args.batch_size * args.seq_len,
        "train_seconds": train_seconds, "avg_tok_per_sec": tokens_seen / train_seconds,
        "last_train_loss": last[-1], "mean_window": len(last),
        "data": args.data, "device": device_name(device), "dtype": str(dtype), "compile": use_compile,
        "params": raw_model.num_params(), "config": asdict(raw_model.config), "steps": step,
        "tokens_per_step": tokens_per_step, "tokens_seen": tokens_seen,
        "epochs_completed": train_loader.epoch, "train_minutes": train_seconds / 60,
        # medyan: compile'ın yavaşlattığı ilk adım sonucu bozmasın
        "tok_per_sec": statistics.median(r["tok_per_sec"] for r in train_rows) if train_rows else None,
        "train_loss": statistics.mean(last) if last else None,  # son 20 adımın ortalaması
        "val_loss": val_loss,
    }
    write_json(summary, os.path.join(args.out, "summary.json"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
