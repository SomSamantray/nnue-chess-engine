"""High-throughput memory-mapped .wbin dataset loader for PyTorch NNUE training (v1 & v2)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from shard_format import WBIN_DTYPE, decode_batch_features, decode_batch_features_v2


class WbinBatchDataset(IterableDataset):
    """Yields pre-collated EmbeddingBag batches directly from memory-mapped .wbin shards.

    When arch == 'v1', yields:
      (us_indices, them_indices, offsets, scores, results)
    When arch == 'v2', yields:
      (us_indices, them_indices, offsets, out_buckets, scores, results)
    """

    def __init__(
        self,
        shard_paths: List[Path],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 20261207,
        chunk_batches: int = 32,
        drop_last: bool = False,
        arch: str = "v1",
    ) -> None:
        super().__init__()
        if arch not in ("v1", "v2"):
            raise ValueError(f"Unsupported NNUE arch: {arch!r}")
        self.shard_paths = [Path(p) for p in shard_paths]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.chunk_batches = max(1, chunk_batches)
        self.drop_last = drop_last
        self.arch = arch
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _shard_slice_for_worker(self) -> List[Path]:
        info = get_worker_info()
        if info is None:
            return list(self.shard_paths)
        return [p for i, p in enumerate(self.shard_paths) if i % info.num_workers == info.id]

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        rng = np.random.default_rng(self.seed + self.epoch * 9973 + worker_id * 131)

        shards = self._shard_slice_for_worker()
        if self.shuffle and len(shards) > 1:
            order = rng.permutation(len(shards))
            shards = [shards[i] for i in order]

        chunk_size = self.batch_size * self.chunk_batches
        for shard_path in shards:
            mm = np.memmap(shard_path, dtype=WBIN_DTYPE, mode="r")
            total = len(mm)
            for start in range(0, total, chunk_size):
                end = min(total, start + chunk_size)
                chunk = np.array(mm[start:end], copy=True)
                if self.shuffle and len(chunk) > 1:
                    perm = rng.permutation(len(chunk))
                    chunk = chunk[perm]

                for b_start in range(0, len(chunk), self.batch_size):
                    b_end = min(len(chunk), b_start + self.batch_size)
                    if self.drop_last and (b_end - b_start) < self.batch_size:
                        continue
                    sub = chunk[b_start:b_end]
                    if self.arch == "v2":
                        us_idx, th_idx, offsets, out_b, scores, results = decode_batch_features_v2(sub)
                        yield (
                            torch.from_numpy(us_idx),
                            torch.from_numpy(th_idx),
                            torch.from_numpy(offsets),
                            torch.from_numpy(out_b),
                            torch.from_numpy(scores),
                            torch.from_numpy(results),
                        )
                    else:
                        us_idx, th_idx, offsets, scores, results = decode_batch_features(sub)
                        yield (
                            torch.from_numpy(us_idx),
                            torch.from_numpy(th_idx),
                            torch.from_numpy(offsets),
                            torch.from_numpy(scores),
                            torch.from_numpy(results),
                        )
