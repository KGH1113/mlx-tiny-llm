from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import requests


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_DATA_DIR = Path("data")
DEFAULT_DATA_PATH = DEFAULT_DATA_DIR / "tinyshakespeare.txt"


def download_dataset(data_path: Path = DEFAULT_DATA_PATH, data_url: str = DATA_URL) -> None:
  data_path.parent.mkdir(parents=True, exist_ok=True)

  if data_path.exists():
    print(f"dataset already exists: {data_path}")
    return

  print("downloading tiny shakespeare...")
  response = requests.get(data_url, timeout=30)
  response.raise_for_status()

  data_path.write_text(response.text, encoding="utf-8")
  print(f"saved: {data_path}")


def load_text(data_path: Path = DEFAULT_DATA_PATH) -> str:
  return data_path.read_text(encoding="utf-8")


def split_token_ids(token_ids: list[int], train_ratio: float = 0.9) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
  data = np.array(token_ids, dtype=np.int32)
  split = int(len(data) * train_ratio)
  return data[:split], data[split:]
