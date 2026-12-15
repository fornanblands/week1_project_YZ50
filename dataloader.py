"""Görev 1 - Parça dosyalarından sırayla (x, y) batch'i okuyan data loader."""

import glob
import os

import numpy as np
import torch


class ShardLoader:
    """Parçaları sırayla dolaşır, bitince başa döner (yeni epoch).

    Dosyalar memory-map ile açılır: yalnızca o anki batch'in token'ları RAM'e okunur.
    """

    def __init__(self, data_dir, split, B, T):
        assert split in ("train", "val")
        self.B, self.T = B, T
        need = B * T + 1  # y, x'in bir kaydırılmışı olduğu için +1
        paths = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.npy")))
        if not paths:
            raise FileNotFoundError(f"{data_dir} içinde {split} parçası yok; önce prepare_data.py çalıştır")
        # Son parça kısa kalmış olabilir; tek batch bile çıkmıyorsa atla.
        self.paths = [f for f in paths if len(np.load(f, mmap_mode="r")) >= need]
        if not self.paths:
            raise ValueError(f"{split} parçaları tek batch ({need:,} token) için bile kısa; "
                             "batch'i ya da dizi boyunu küçült")
        self.reset()

    def reset(self):
        self.epoch = 0
        self._open(0)

    def _open(self, shard, position=0):
        self.shard, self.position = shard, position
        self.tokens = np.load(self.paths[shard], mmap_mode="r")

    def next_batch(self):
        n = self.B * self.T
        if self.position + n + 1 > len(self.tokens):
            self.epoch += (self.shard + 1) // len(self.paths)
            self._open((self.shard + 1) % len(self.paths))
        # uint16 -> int64: torch embedding/cross_entropy indeksleri int64 ister
        buf = torch.from_numpy(self.tokens[self.position : self.position + n + 1].astype(np.int64))
        self.position += n
        return buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)

    # Eğitim yarıda kalırsa aynı yerden sürdürebilmek için
    def state_dict(self):
        return {"epoch": self.epoch, "shard": self.shard, "position": self.position}

    def load_state_dict(self, state):
        self.epoch = state["epoch"]
        self._open(state["shard"], state["position"])
