#!/usr/bin/env python3
from pathlib import Path

import chess.pgn
import numpy as np
from state import State


def get_dataset(num_samples=None):
  X, Y = [], []
  values = {'1/2-1/2': 0, '0-1': -1, '1-0': 1}
  if num_samples is not None and num_samples < 0:
    raise ValueError("num_samples must be nonnegative")

  for path in sorted(Path("data").iterdir()):
    if num_samples is not None and len(X) >= num_samples:
      break
    if not path.is_file() or path.suffix.lower() != ".pgn":
      continue
    with path.open(encoding="utf-8-sig", errors="replace") as pgn:
      while num_samples is None or len(X) < num_samples:
        game = chess.pgn.read_game(pgn)
        if game is None:
          break
        result = game.headers["Result"]
        if result not in values:
          continue
        board = game.board()
        for move in game.mainline_moves():
          board.push(move)
          X.append(State(board).serialize())
          Y.append(values[result])
          if len(X) == num_samples:
            break
  return np.asarray(X, dtype=np.uint8).reshape(-1, 5, 8, 8), np.asarray(Y, dtype=np.int64)


if __name__ == "__main__":
  X, Y = get_dataset(5_000_000)
  Path("processed").mkdir(exist_ok=True)
  np.savez("processed/dataset_5M.npz", X, Y)
