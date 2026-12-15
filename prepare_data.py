"""Görev 1 - Metni GPT-2 tokenizer'ıyla token'la ve parça (shard) dosyalarına böl.

    python prepare_data.py --source fineweb-edu --out data/fineweb_edu     # İngilizce
    python prepare_data.py --source fineweb2-tr --out data/turkce          # Türkçe
    python prepare_data.py --source metinlerim/ --out data/turkce          # kendi .txt dosyaların

Çıktı: uint16 .npy dosyaları. İlk parça doğrulama (val), kalanlar eğitim (train).
"""

import argparse
import glob
import itertools
import os
import random
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from tqdm import tqdm

from utils import EOT, enc, write_json

HF_SOURCES = {
    "fineweb-edu": "datasets/HuggingFaceFW/fineweb-edu/sample/10BT",
    "fineweb2-tr": "datasets/HuggingFaceFW/fineweb-2/data/tur_Latn/train",
}
CHARS_PER_DOC = 4000


def stream_hf(source):
    """Yalnızca metin sütununu, dosyanın ihtiyaç duyulan kısmından oku."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    paths = sorted(path for path in fs.ls(HF_SOURCES[source], detail=False) if path.endswith(".parquet"))
    if not paths:
        raise FileNotFoundError(f"{source} için Parquet dosyası bulunamadı")
    for path in paths:
        with fs.open(path, "rb", block_size=16 * 1024**2) as f:
            pf = pq.ParquetFile(f, pre_buffer=False)
            for batch in pf.iter_batches(batch_size=512, columns=["text"], use_threads=False):
                yield from batch.column(0).to_pylist()


def read_text_files(path, seed=1337):
    """Yerel .txt dosyalarını satır sınırından ~4000 karakterlik belgelere böler ve karıştırır.

    Karıştırmasak val yalnızca ilk dosyadan oluşurdu ve eğitimden farklı bir dağılımı ölçerdi.
    """
    files = sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True)) if os.path.isdir(path) else [path]
    docs = []
    for name in files:
        with open(name, encoding="utf-8") as f:
            chunk, size = [], 0
            for line in f:
                chunk.append(line)
                size += len(line)
                if size >= CHARS_PER_DOC:
                    docs.append("".join(chunk))
                    chunk, size = [], 0
            if chunk:
                docs.append("".join(chunk))
    random.Random(seed).shuffle(docs)
    return docs


def tokenize(docs, batch_size=256):
    """Her belgeyi [EOT, t1, t2, ...] biçiminde uint16 dizisine çevirir."""
    docs = (d.strip() for d in docs)
    docs = (d for d in docs if d)
    while batch := list(itertools.islice(docs, batch_size)):
        for ids in enc.encode_ordinary_batch(batch, num_threads=os.cpu_count() or 1):
            yield np.array([EOT] + ids, dtype=np.uint16)  # en büyük id 50256 < 65536


def write_shards(docs, out_dir, shard_size, max_tokens):
    """Belgeleri sabit boylu parçalara yazar; parça başına token sayısını döndürür."""
    if shard_size < 1 or max_tokens < 1:
        raise ValueError("Parça boyutu ve token sayısı pozitif olmalı")
    buf = np.empty(shard_size, dtype=np.uint16)
    filled, written = 0, []

    def flush():
        nonlocal filled
        split = "val" if not written else "train"
        np.save(os.path.join(out_dir, f"{split}_{len(written):05d}.npy"), buf[:filled])
        written.append(filled)
        filled = 0

    with tqdm(total=max_tokens, unit="token", unit_scale=True) as bar:
        for ids in docs:
            ids = ids[: max_tokens - sum(written) - filled]
            while len(ids):
                n = min(len(ids), shard_size - filled)
                buf[filled : filled + n] = ids[:n]
                filled += n
                ids = ids[n:]
                bar.update(n)
                if filled == shard_size:
                    flush()
                    if len(written) == 1:
                        break  # val'in son belgesinin devamı train'e sızmasın: kalanını at
            if sum(written) + filled >= max_tokens:
                break
    if filled:
        flush()
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="fineweb-edu", help="fineweb-edu | fineweb2-tr | .txt dosyası ya da klasörü")
    p.add_argument("--out", default="data/fineweb_edu")
    p.add_argument("--tokens", type=int, default=50_000_000, help="toplam token (val dahil)")
    p.add_argument("--shard-size", type=int, default=5_000_000, help="parça başına token")
    args = p.parse_args()

    if args.source not in HF_SOURCES and not os.path.exists(args.source):
        p.error(f"Kaynak bulunamadı: {args.source}")
    if args.shard_size < 2 or args.tokens <= args.shard_size:
        p.error("En az iki tokenlık parça seç. Toplam token sayısı bir parçadan büyük olmalı.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.npy")) or (out / "meta.json").exists():
        p.error(f"{out} içinde veri var. Yeni bir deneme için başka bir klasör seç.")

    docs = stream_hf(args.source) if args.source in HF_SOURCES else (d for d in read_text_files(args.source))
    # İndirme kesilirse eksik parçalar eğitim dosyalarının arasına karışmasın.
    with closing(docs), tempfile.TemporaryDirectory(dir=out) as temp:
        sizes = write_shards(tokenize(docs), temp, args.shard_size, args.tokens)
        if len(sizes) < 2:
            p.error(f"{sum(sizes):,} token bulundu. Daha küçük --shard-size veya daha çok belge gerekli.")
        for part in sorted(Path(temp).glob("*.npy")):
            part.replace(out / part.name)
    write_json({"source": args.source, "tokenizer": "gpt2", "val_tokens": sizes[0],
                "train_tokens": sum(sizes[1:]), "shards": len(sizes)}, out / "meta.json")
    print(f"{len(sizes)} parça yazıldı -> {args.out} | val {sizes[0]:,} token | train {sum(sizes[1:]):,} token")


if __name__ == "__main__":
    main()
