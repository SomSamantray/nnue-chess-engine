"""Lightweight zero-dependency UCI engine match runner for local smoke gauntlets."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class UCIPlayerConfig:
    binary: Path
    options: Dict[str, str]
    movetime_ms: int = 40


@dataclass
class MatchSummary:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    crashes: int = 0
    forfeits: int = 0
    games_played: int = 0


class UCIProcess:
    def __init__(self, cfg: UCIPlayerConfig) -> None:
        self.cfg = cfg
        self.proc = subprocess.Popen(
            [str(cfg.binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        for k, v in cfg.options.items():
            self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str) -> List[str]:
        assert self.proc.stdout is not None
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Engine exited unexpectedly waiting for {token}")
            s = line.strip()
            lines.append(s)
            if s == token or s.startswith(token + " "):
                return lines

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._read_until("readyok")

    def go_position(self, start_fen: Optional[str], moves: List[str], movetime_ms: int) -> Tuple[str, Optional[int]]:
        if start_fen:
            pos_cmd = f"position fen {start_fen}"
        else:
            pos_cmd = "position startpos"
        if moves:
            pos_cmd += " moves " + " ".join(moves)
        self._send(pos_cmd)
        self._send(f"go movetime {movetime_ms}")
        lines = self._read_until("bestmove")
        last_score: Optional[int] = None
        best = "0000"
        for line in lines:
            parts = line.split()
            if "score" in parts:
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    if parts[idx + 1] == "cp":
                        try:
                            last_score = int(parts[idx + 2])
                        except ValueError:
                            pass
                    elif parts[idx + 1] == "mate":
                        try:
                            m = int(parts[idx + 2])
                            last_score = 30000 if m > 0 else -30000
                        except ValueError:
                            pass
            if line.startswith("bestmove "):
                best = parts[1] if len(parts) >= 2 else "0000"
        return best, last_score

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=3)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def play_single_game(
    white: UCIProcess,
    black: UCIProcess,
    start_fen: Optional[str] = None,
    max_plies: int = 160,
    adjudicate_cp: int = 1200,
) -> Tuple[int, bool]:
    """Play one game. Returns (result_for_white: +1/0/-1, crashed: bool)."""
    try:
        white.new_game()
    except Exception:
        return -1, True
    try:
        black.new_game()
    except Exception:
        return 1, True

    moves: List[str] = []
    stm_white = True
    if start_fen:
        parts = start_fen.split()
        if len(parts) >= 2 and parts[1] == "b":
            stm_white = False

    adjudicate_streak = 0
    adjudicate_side = 0
    prev_score: Optional[int] = None

    for _ in range(max_plies):
        player = white if stm_white else black
        try:
            best, score = player.go_position(start_fen, moves, player.cfg.movetime_ms)
        except Exception:
            return (-1 if stm_white else 1), True

        if best == "0000" or len(best) < 4:
            # Side to move has no legal move: checkmate if mated score reported (mate 0 / <= -20000)
            # or if the previous ply announced a forced mate (>= 20000).
            is_mated = (score is not None and score <= -20000) or (
                score is None and prev_score is not None and prev_score >= 20000
            )
            if is_mated:
                return (-1 if stm_white else 1), False
            return 0, False

        moves.append(best)
        if score is not None and abs(score) >= adjudicate_cp:
            winner = (1 if score > 0 else -1) * (1 if stm_white else -1)
            if winner == adjudicate_side:
                adjudicate_streak += 1
            else:
                adjudicate_side = winner
                adjudicate_streak = 1
            if adjudicate_streak >= 6:
                return adjudicate_side, False
        else:
            adjudicate_streak = 0

        prev_score = score
        stm_white = not stm_white

    return 0, False


def run_match(
    player_a: UCIPlayerConfig,
    player_b: UCIPlayerConfig,
    openings: List[Optional[str]],
    max_plies: int = 120,
) -> MatchSummary:
    """Play paired color-swapped games across the given opening FENs."""
    summary = MatchSummary()
    pa = UCIProcess(player_a)
    pb = UCIProcess(player_b)
    try:
        for fen in openings:
            for swap in (False, True):
                if not pa.is_alive():
                    pa.close()
                    pa = UCIProcess(player_a)
                if not pb.is_alive():
                    pb.close()
                    pb = UCIProcess(player_b)
                w_proc, b_proc = (pb, pa) if swap else (pa, pb)
                res_w, crashed = play_single_game(w_proc, b_proc, start_fen=fen, max_plies=max_plies)
                summary.games_played += 1
                if crashed:
                    summary.crashes += 1
                res_a = -res_w if swap else res_w
                if res_a > 0:
                    summary.wins += 1
                elif res_a < 0:
                    summary.losses += 1
                else:
                    summary.draws += 1
    finally:
        pa.close()
        pb.close()
    return summary
