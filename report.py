"""Bir deneyin eğitim günlüğünden grafiği ve sonuç raporunu hazırlar."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(n, digits=0):
    return f"{n:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def moving_average(values, window):
    half = window // 2
    parts = (values[max(0, i - half):i + half + 1] for i in range(len(values)))
    return [sum(p) / len(p) for p in parts]


def plot_loss(log, path):
    train = [r for r in log if r["type"] == "train"]
    val = [r for r in log if r["type"] == "val"]
    x, y = [r["tokens"] for r in train], [r["loss"] for r in train]
    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=170)
    ax.plot(x, y, color="#227799", lw=0.9, alpha=0.27)
    window = max(1, min(21, len(y) // 10)) // 2 * 2 + 1
    label = f"Eğitim ({window} adımlık ortalama)" if window > 1 else "Eğitim"
    ax.plot(x, moving_average(y, window), color="#096687", lw=2, label=label)
    ax.plot([r["tokens"] for r in val], [r["loss"] for r in val], color="#C4561D",
            lw=2, marker="o", ms=6, mec="white", label="Doğrulama")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, 2).rstrip("0").rstrip(",")))
    ax.set_xlabel("Eğitimde görülen token sayısı", labelpad=8)
    ax.set_ylabel("Kayıp (çapraz entropi)", labelpad=8)
    ax.grid(axis="y", color="#E1E7E9", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#415361", length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DCE5E9")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pick_evenly(rows, n):
    if len(rows) <= n:
        return rows
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]


def compatible(own, ref, turkish):
    if own.get("scoring") != ref.get("scoring") or not own.get("scoring"):
        return False
    if turkish:
        if not own.get("bpb_sha256") or any(own.get(k) != ref.get(k)
                                            for k in ("bpb_sha256", "bpb_block", "bpb_targets")):
            return False
        if "examples" not in own and "examples" not in ref:
            return True
    return bool(own.get("question_sha256")) and all(own.get(k) == ref.get(k)
                                                    for k in ("question_sha256", "examples", "labels"))


def comparison(run, summary, kind):
    tr = kind == "turkish_eval"
    path = run / (kind + ".json")
    if not path.exists():
        return []
    own = read_json(path)
    if own.get("run_id") != summary["run_id"] or own.get("step") != summary["steps"]:
        raise ValueError("Puanlar bu eğitim kaydına ait değil. Son modelle ölçümü tekrarla.")
    title = "Türkçe değerlendirme" if tr else "HellaSwag"
    lines = [f"## {title}", ""]
    other = run / (kind + "_gpt2.json")
    if not other.exists():
        other = run.parent / "openai" / (kind + "_gpt2.json")
    ref = read_json(other) if other.exists() else None
    if ref and (ref.get("hf") != "gpt2" or not compatible(own, ref, tr)):
        raise ValueError("İki ölçümün verisi veya puanlama yöntemi farklı. İki modeli aynı ayarlarla ölç.")
    rows = [("Eğitilen GPT-2", own)]
    if ref:
        rows.append(("OpenAI GPT-2", ref))
    if tr:
        lines += [f"Bayt başına bit hesabında ayraçlar çıkarılınca {fmt(own['bpb_targets'])} hedef kaldı. "
                  "Daha düşük değer, modelin aynı metni daha iyi tahmin ettiğini gösterir.", ""]
    if own.get("examples"):
        lines += ["| Model | Doğru / soru | Doğruluk |" + (" Bit/bayt |" if tr else ""),
                  "|---|---:|---:|" + ("---:|" if tr else "")]
        for name, r in rows:
            lines.append(f"| {name} | {fmt(r['correct'])} / {fmt(r['examples'])} | %{fmt(100*r['acc_norm'], 2)} |"
                         + (f" {fmt(r['bits_per_byte'], 3)} |" if tr else ""))
        lines += ["", "Her seçenekte yalnızca devam metnini puanladım. Token başına ortalama kaybı "
                  "en düşük olan şıkkı seçtim. Dört seçenekten rastgele birini seçince beklenen doğruluk %25.", ""]
        if ref:
            diff = 100 * (ref["correct"] - own["correct"]) / own["examples"]
            if diff:
                lead = "OpenAI GPT-2" if diff > 0 else "Eğitilen model"
                lines += [f"{lead} bu sorularda {fmt(abs(diff), 2)} yüzde puan önde.", ""]
            else:
                lines += ["İki model de aynı sayıda soruyu doğru yanıtladı.", ""]
        if tr:
            lines += ["Üç cümleyi izleyen gerçek cümleyi, aynı belgenin ilerleyen bölümlerinden alınan üç seçenekle "
                      "karşılaştırdım. Bazı seçenekler de metne uyabilir. Bu testin puanı İngilizce HellaSwag "
                      "puanıyla doğrudan karşılaştırılamaz.", ""]
        else:
            lines += [f"Bu eğitimde model {fmt(summary['tokens_seen'])} token gördü. Hazır GPT-2 farklı bir metin "
                      "derlemi olan WebText üzerinde önceden eğitildi. Günlük bir olayın nasıl devam edeceğini seçmek "
                      "için sık geçen sözcükleri tanımak tek başına yeterli olmayabilir. Eğitim miktarıyla metin "
                      "türünün etkilerini bu deneyde ayrı ayrı ölçmedim.", ""]
    elif tr:
        lines += ["Yeterince uzun belge bulunamadığı için devam seçme testi yapılamadı.", ""]
        for name, r in rows:
            lines += [f"- {name} için {fmt(r['bits_per_byte'], 3)} bit/bayt"]
        lines.append("")
    if not ref:
        lines += ["Hazır GPT-2 için bu deneyle eşleşen bir ölçüm henüz yok.", ""]
    return lines


def sample_texts(log, prompt, count_words=True):
    rows = [r for r in log if r["type"] == "sample"]
    lines = ["## Metin nasıl değişti?", "",
             "Her ölçümde aynı başlangıcı ve aynı rastgelelik tohumunu kullandım. Aşağıdaki metinler "
             "her adımda üretilen iki örnekten ilki. Ham çıktılar günlükte duruyor.", ""]
    counts = []
    for row in (rows[0], rows[-1]):
        words = re.findall(r"[^\W\d_]+", row["texts"][0].removeprefix(prompt).lower(), re.UNICODE)
        if words:
            counts.append(Counter(words).most_common(1)[0])
    if len(counts) == 2 and count_words:
        (first, a), (last, b) = counts
        lines += [f"Başlangıcı saymazsam ilk örnekte “{first}” {a} kez, son örnekte “{last}” {b} kez geçiyor. "
                  "Her iki örnekte de en sık geçen sözcüklerden birini saydım.", ""]
    for r in pick_evenly(rows, 6):
        label = f"{fmt(r['step'])}. adım" if r["step"] else "Eğitim öncesi"
        lines += [f"**{label} · {fmt(r['tokens'])} token**", "",
                  "    " + r["texts"][0].replace("\n", "\n    "), ""]
    return lines


def build_markdown(run, summary, log):
    s, run = summary, Path(run)
    data = s["dataset"]
    val = [r for r in log if r["type"] == "val"]
    if len([r for r in log if r["type"] == "train"]) != s["steps"] or val[-1]["tokens"] != s["tokens_seen"]:
        raise ValueError("Eğitim günlüğü ve özet aynı adımda bitmiyor.")
    lines = ["# GPT-2 eğitimi", "", "| Ölçüm | Sonuç |", "|---|---:|",
             f"| Donanım | {s['device']} ({s['dtype'].replace('torch.', '')}) |",
             f"| Parametre sayısı | {fmt(s['params'])} |",
             f"| Eğitim süresi | {fmt(s['train_seconds'], 2)} saniye |",
             f"| Adım sayısı | {fmt(s['steps'])} |",
             f"| Eğitimde görülen token | {fmt(s['tokens_seen'])} |",
             f"| Ortalama hız | {fmt(s['avg_tok_per_sec'], 1)} token/s |",
             f"| Son adımın eğitim kaybı | {fmt(s['last_train_loss'], 4)} |",
             f"| Son {s['mean_window']} adımın ortalama kaybı | {fmt(s['train_loss'], 4)} |",
             f"| Başlangıçtaki doğrulama kaybı | {fmt(val[0]['loss'], 4)} |",
             f"| Son doğrulama kaybı | {fmt(s['val_loss'], 4)} |", ""]
    if data:
        lines += [f"`{data['source']}` verisini GPT-2 tokenizer’ıyla {data['shards']} parçaya böldüm. "
                  f"Eğitime {fmt(data['train_tokens'])}, doğrulamaya {fmt(data['val_tokens'])} token ayırdım.", ""]
    lines += [f"Her doğrulamada aynı {fmt(s['val_targets'])} hedefi kullandım. Ortalama hızı hesaplarken "
              "yalnızca eğitim adımlarında geçen süreyi aldım. Örnek üretimi, doğrulama ve kayıt bu süreye dahil değil.",
              "", "![Eğitim ve doğrulama kayıpları](loss.png)", ""]
    lines += comparison(run, s, "hellaswag") + comparison(run, s, "turkish_eval")
    notes = run / "yorum.md"
    lines += sample_texts(log, s["settings"]["prompt"], not notes.is_file())
    if notes.is_file():
        lines += ["## Gözlemler", "", notes.read_text(encoding="utf-8").strip(), ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    run = p.parse_args().run
    log = [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if line]
    md = build_markdown(run, read_json(run / "summary.json"), log)
    plot_loss(log, run / "loss.png")
    (run / "RESULTS.md").write_text(md, encoding="utf-8")
    print(f"{run}/loss.png ve {run}/RESULTS.md hazır.")


if __name__ == "__main__":
    main()
