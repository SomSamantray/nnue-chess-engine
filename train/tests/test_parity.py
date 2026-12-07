"""End-to-end trainer smoke test + exact PyTorch-vs-C++ quantized NNUE parity test."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
TRAIN_DIR = REPO_ROOT / "train"
ENGINE_BIN = REPO_ROOT / "engine" / "build" / "nnue-chess"

for d in (DATA_DIR, TRAIN_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from export_nnue import quantized_eval_fen
from nnue_train import train_nnue
from pack_shards import generate_synthetic_shards


TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
    "4k3/3q4/8/8/8/8/8/4K3 b - - 0 1",
]


def query_cpp_nnue_evals(nnue_path: Path, fens: list[str]) -> list[int]:
    if not ENGINE_BIN.exists():
        raise FileNotFoundError(f"Compiled engine binary not found at {ENGINE_BIN}")
    cmds = [f"setoption name EvalFile value {nnue_path}"]
    for fen in fens:
        cmds.append(f"position fen {fen}")
        cmds.append("eval")
    cmds.append("quit")
    proc = subprocess.run(
        [str(ENGINE_BIN)],
        input="\n".join(cmds) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    evals = []
    for line in proc.stdout.splitlines():
        if line.startswith("eval nnue "):
            evals.append(int(line.split()[2]))
    return evals


class TestTrainerAndParity(unittest.TestCase):
    def test_smoke_train_resume_and_exact_cpp_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            shard_dir = tdp / "shards"
            out_dir = tdp / "out"
            generate_synthetic_shards(shard_dir, num_records=4096, shard_size=2048)

            # Train 2 epochs
            s1 = train_nnue(shard_dir=shard_dir, output_dir=out_dir, preset_name="smoke", epochs_override=2)
            self.assertEqual(s1["epochs_completed"], 2)
            ckpt = Path(s1["checkpoint_path"])
            nnue_path = Path(s1["nnue_path"])
            self.assertTrue(ckpt.exists())
            self.assertTrue(nnue_path.exists())

            # Resume for 1 additional epoch
            s2 = train_nnue(
                shard_dir=shard_dir,
                output_dir=out_dir,
                preset_name="smoke",
                epochs_override=3,
                resume_checkpoint=ckpt,
            )
            self.assertEqual(s2["epochs_completed"], 1)

            # Verify exact 0-cp integer parity between Python quantized eval and C++ engine
            raw_bytes = nnue_path.read_bytes()
            cpp_evals = query_cpp_nnue_evals(nnue_path, TEST_FENS)
            self.assertEqual(len(cpp_evals), len(TEST_FENS))
            for fen, cpp_cp in zip(TEST_FENS, cpp_evals):
                py_cp = quantized_eval_fen(raw_bytes, fen)
                self.assertEqual(
                    py_cp,
                    cpp_cp,
                    msg=f"Quantized NNUE parity mismatch on {fen}: py={py_cp} vs cpp={cpp_cp}",
                )


if __name__ == "__main__":
    unittest.main()
