"""Unit tests for the .wbin WDL binary shard format and pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1]
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from fetch_shards import fetch_from_manifest, sha256_file, verify_or_download
from pack_shards import (
    BULLET_STRUCT,
    convert_bullet_to_wbin,
    convert_text_to_wbin,
    generate_synthetic_shards,
)
from shard_format import (
    RECORD_SIZE,
    WBIN_DTYPE,
    decode_batch_features,
    nnue_feature_index,
    pack_fen_record,
    unpack_record,
)


class TestShardFormat(unittest.TestCase):
    def test_fen_pack_unpack_roundtrip(self) -> None:
        fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"
        raw = pack_fen_record(fen, score=-145, result=0)
        self.assertEqual(len(raw), RECORD_SIZE)
        rec = unpack_record(raw)
        self.assertEqual(rec.stm, 1)
        self.assertEqual(rec.score, -145)
        self.assertEqual(rec.result, 0)
        self.assertEqual(len(rec.pieces), 32)

    def test_vectorized_decode_matches_reference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            generate_synthetic_shards(out, num_records=512, shard_size=512)
            arr = np.fromfile(out / "shard_0000.wbin", dtype=WBIN_DTYPE)
            us_idx, th_idx, offsets, scores, results = decode_batch_features(arr)
            self.assertEqual(len(offsets), 512)
            for i in range(64):
                rec = unpack_record(arr[i].tobytes())
                start = int(offsets[i])
                end = int(offsets[i + 1]) if i + 1 < len(offsets) else len(us_idx)
                ref_us = [nnue_feature_index(rec.stm, code, sq) for sq, code in rec.pieces]
                ref_th = [nnue_feature_index(1 - rec.stm, code, sq) for sq, code in rec.pieces]
                self.assertEqual(us_idx[start:end].tolist(), ref_us)
                self.assertEqual(th_idx[start:end].tolist(), ref_th)
                self.assertAlmostEqual(float(scores[i]), float(rec.score))
                self.assertAlmostEqual(float(results[i]), rec.result * 0.5)

    def test_text_conversion_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "sample.epd"
            src.write_text(
                "\n".join([
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 35 | 1.0",
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1 | 25000 | 1.0",  # filtered
                    "bad fen line | 10 | 0.5",  # filtered
                    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1 | 180 | 1.0",
                ]) + "\n",
                encoding="utf-8",
            )
            manifest = convert_text_to_wbin(src, tdp / "out", white_relative=True)
            self.assertEqual(manifest["total_records"], 2)
            self.assertEqual(manifest["skipped"], 2)
            arr = np.fromfile(tdp / "out" / "shard_0000.wbin", dtype=WBIN_DTYPE)
            # First row was Black to move with white_relative=True -> flipped score & wdl
            self.assertEqual(int(arr[0]["score"]), -35)
            self.assertEqual(int(arr[0]["result"]), 0)
            self.assertEqual(int(arr[1]["score"]), 180)
            self.assertEqual(int(arr[1]["result"]), 2)

    def test_bullet_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bpath = tdp / "sample.data"
            # Two kings: own K (5) on e1 (4), opp K (13) on e8 (60)
            occ = (1 << 4) | (1 << 60)
            pbytes = bytearray(16)
            pbytes[0] = 5 | (13 << 4)
            raw = BULLET_STRUCT.pack(occ, bytes(pbytes), 42, 1, 4, 60, b"\x00\x00\x00")
            bpath.write_bytes(raw)
            manifest = convert_bullet_to_wbin(bpath, tdp / "out")
            self.assertEqual(manifest["total_records"], 1)
            rec = unpack_record((tdp / "out" / "shard_0000.wbin").read_bytes())
            self.assertEqual(rec.pieces, [(4, 5), (60, 11)])
            self.assertEqual(rec.score, 42)
            self.assertEqual(rec.result, 1)

    def test_fetch_checksum_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "remote.wbin"
            src.write_bytes(b"test-shard-payload-12345")
            good_sha = sha256_file(src)
            url = src.resolve().as_uri()

            # Valid checksum passes
            dest = verify_or_download(url, tdp / "dl" / "shard_0000.wbin", expected_sha256=good_sha)
            self.assertEqual(dest.read_bytes(), b"test-shard-payload-12345")

            # Mismatched checksum raises and cleans up partial file
            with self.assertRaises(ValueError):
                verify_or_download(url, tdp / "dl" / "bad.wbin", expected_sha256="0" * 64)
            self.assertFalse((tdp / "dl" / "bad.wbin").exists())

            # Manifest fetch works
            mpath = tdp / "manifest.json"
            mpath.write_text(
                json.dumps({"shards": [{"file": "shard_0000.wbin", "url": url, "sha256": good_sha}]}),
                encoding="utf-8",
            )
            fetched = fetch_from_manifest(mpath, tdp / "dl2")
            self.assertEqual(len(fetched), 1)


if __name__ == "__main__":
    unittest.main()
