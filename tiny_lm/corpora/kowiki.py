from pathlib import Path


REPO_ID = "wikimedia/wikipedia"
TRAIN_FILES = [
  "20231101.ko/train-00000-of-00003.parquet",
  "20231101.ko/train-00001-of-00003.parquet",
  "20231101.ko/train-00002-of-00003.parquet",
]
DEFAULT_KOWIKI_PATH = Path("data/kowiki.txt")


def download_dataset(data_path: Path = DEFAULT_KOWIKI_PATH, max_chars: int = 0) -> None:
  data_path.parent.mkdir(parents=True, exist_ok=True)

  if data_path.exists():
    print(f"dataset already exists: {data_path}")
    return

  try:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
  except ImportError as exc:
    raise RuntimeError(
      "Korean Wikipedia download requires huggingface_hub and pyarrow. "
      "Install project dependencies with `pip install -e .`."
    ) from exc

  articles: list[str] = []
  total_chars = 0
  print("downloading Korean Wikipedia...")

  for filename in TRAIN_FILES:
    parquet_path = hf_hub_download(
      repo_id=REPO_ID,
      filename=filename,
      repo_type="dataset",
    )
    table = pq.read_table(parquet_path, columns=["title", "text"])
    titles = table.column("title").to_pylist()
    texts = table.column("text").to_pylist()

    for title, text in zip(titles, texts, strict=False):
      text_value = str(text).strip()
      if not text_value:
        continue

      title_value = str(title).strip()
      if title_value:
        article = f"{title_value}\n{text_value}"
      else:
        article = text_value

      articles.append(article)
      total_chars += len(article)
      if max_chars > 0 and total_chars >= max_chars:
        break

    if max_chars > 0 and total_chars >= max_chars:
      break

  data_path.write_text("\n\n".join(articles), encoding="utf-8")
  print(f"saved: {data_path}")
