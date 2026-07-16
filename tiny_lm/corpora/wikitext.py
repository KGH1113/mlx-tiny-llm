from pathlib import Path

REPO_ID = "Salesforce/wikitext"
TRAIN_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
DEFAULT_WIKITEXT2_PATH = Path("data/wikitext2.txt")


def download_dataset(data_path: Path = DEFAULT_WIKITEXT2_PATH) -> None:
  data_path.parent.mkdir(parents=True, exist_ok=True)

  if data_path.exists():
    print(f"dataset already exists: {data_path}")
    return

  try:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
  except ImportError as exc:
    raise RuntimeError(
      "WikiText-2 download requires huggingface_hub and pyarrow. "
      "Install project dependencies with `pip install -e .`."
    ) from exc

  print("downloading WikiText-2 raw...")
  parquet_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=TRAIN_FILE,
    repo_type="dataset",
  )
  table = pq.read_table(parquet_path, columns=["text"])
  lines = [str(value) for value in table.column("text").to_pylist() if str(value).strip()]
  text = "\n".join(lines)

  data_path.write_text(text, encoding="utf-8")
  print(f"saved: {data_path}")
