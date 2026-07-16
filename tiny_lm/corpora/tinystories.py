import shutil
from pathlib import Path


REPO_ID = "roneneldan/TinyStories"
DEFAULT_TINYSTORIES_PATH = Path("data/tinystories.txt")

FILENAMES = {
  "original": {
    "train": "TinyStories-train.txt",
    "validation": "TinyStories-valid.txt",
  },
  "gpt4": {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "validation": "TinyStoriesV2-GPT4-valid.txt",
  },
}


def download_dataset(
  data_path: Path = DEFAULT_TINYSTORIES_PATH,
  version: str = "original",
  split: str = "train",
) -> None:
  data_path.parent.mkdir(parents=True, exist_ok=True)

  if data_path.exists():
    print(f"dataset already exists: {data_path}")
    return

  try:
    from huggingface_hub import hf_hub_download
  except ImportError as exc:
    raise RuntimeError(
      "TinyStories download requires huggingface_hub. Install project dependencies first."
    ) from exc

  filename = FILENAMES[version][split]
  print(f"downloading TinyStories {version} {split}...")
  cached_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=filename,
    repo_type="dataset",
  )
  shutil.copyfile(cached_path, data_path)
  print(f"saved: {data_path}")

