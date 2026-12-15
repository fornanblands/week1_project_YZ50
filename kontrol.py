"""Arşivdeki raporun sayısal kontrolleri. Yalnızca Python standart kütüphanesi gerekir."""

import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "sonuclar"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, what):
    if not ok:
        raise ValueError(f"Kayıtlar uyuşmuyor: {what}")


def verify(lang, kind):
    run = ROOT / lang
    s = read(run / "summary.json")
    log = [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    t = [r for r in log if r["type"] == "train"]
    v = [r for r in log if r["type"] == "val"]
    samples = [r for r in log if r["type"] == "sample"]
    check(s["dataset"] == read(run / "veri.json"), "veri")
    check([r["step"] for r in t] == list(range(s["steps"])), "adım sırası")
    check([r["step"] for r in samples] == [r["step"] for r in v], "örneklerin adımları")
    check(v[0]["step"] == 0 and v[-1]["step"] == len(t), "doğrulama adımları")
    check(all(r["tokens"] == (i + 1) * s["tokens_per_step"] for i, r in enumerate(t)), "token sayacı")
    check(t[-1]["tokens"] == v[-1]["tokens"] == s["tokens_seen"], "toplam token")
    check(s["last_train_loss"] == t[-1]["loss"] and s["val_loss"] == v[-1]["loss"], "son kayıplar")
    check(math.isclose(s["train_loss"], mean(r["loss"] for r in t[-20:])), "ortalama kayıp")
    elapsed = sum(r["seconds"] for r in t)
    speed = t[-1]["tokens"] / elapsed
    check(math.isclose(elapsed, s["train_seconds"]) and math.isclose(speed, s["avg_tok_per_sec"]), "hız")
    print(f"{lang}  {len(t)} adım, {t[-1]['tokens']} token, {speed:.1f} token/s, "
          f"son eğitim kaybı {t[-1]['loss']:.4f}, son doğrulama kaybı {v[-1]['loss']:.4f}")
    own, ref = (read(run / (kind + suffix + ".json")) for suffix in ("", "_gpt2"))
    check(own["run_id"] == s["run_id"] and own["step"] == s["steps"], "eğitim kaydı")
    check(ref["hf"] == "gpt2", "referans model")
    for key in ("question_sha256", "scoring", "labels", "examples"):
        check(own[key] == ref[key], key)
    if lang == "tr":
        for key in ("bpb_sha256", "bpb_block", "bpb_targets"):
            check(own[key] == ref[key], key)
    for name, row in [("Yeni GPT-2", own), ("OpenAI GPT-2", ref)]:
        p, y = row["predictions"], row["labels"]
        check(len(p) == len(y) == row["examples"], "soru sayısı")
        check(all(a in range(4) for a in p+y), "şık numarası")
        correct = sum(a == b for a,b in zip(p,y))
        check(row["correct"] == correct and math.isclose(row["acc_norm"], correct/len(y)), "doğruluk")
        print(f"  {name}  {correct}/{len(y)}  %{100*correct/len(y):.1f}")
    print(f"  OpenAI GPT-2 eksi yeni GPT-2  {100*(ref['correct']-own['correct'])/own['examples']:+.1f} puan")


if __name__ == "__main__":
    verify("en", "hellaswag")
    verify("tr", "turkish_eval")
