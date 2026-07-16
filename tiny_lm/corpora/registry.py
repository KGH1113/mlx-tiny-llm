import argparse
from pathlib import Path

from tiny_lm.corpora import kowiki, tiny_shakespeare, tinystories, wikitext


DEFAULT_DATASET = "tinyshakespeare"


def resolve_dataset(dataset: str | None) -> str:
  return dataset or DEFAULT_DATASET


def default_data_path(dataset: str) -> Path:
  if dataset == "tinyshakespeare":
    return tiny_shakespeare.DEFAULT_DATA_PATH
  if dataset == "tinystories":
    return tinystories.DEFAULT_TINYSTORIES_PATH
  if dataset == "wikitext2":
    return wikitext.DEFAULT_WIKITEXT2_PATH
  if dataset == "kowiki":
    return kowiki.DEFAULT_KOWIKI_PATH
  raise ValueError(f"unknown dataset: {dataset}")


def default_tokenizer_path(dataset: str) -> Path:
  return Path("artifacts/tokenizers") / f"{dataset}-bpe.json"


def prepare_dataset(args: argparse.Namespace) -> Path:
  dataset = resolve_dataset(args.dataset)
  data_path = Path(args.data_path) if args.data_path is not None else default_data_path(dataset)

  if dataset == "tinyshakespeare":
    tiny_shakespeare.download_dataset(data_path)
  elif dataset == "tinystories":
    tinystories.download_dataset(
      data_path=data_path,
      version=args.tinystories_version,
      split="train",
    )
  elif dataset == "wikitext2":
    wikitext.download_dataset(data_path)
  elif dataset == "kowiki":
    kowiki.download_dataset(data_path, max_chars=args.dataset_limit_chars)
  else:
    raise ValueError(f"unknown dataset: {dataset}")

  return data_path


def resolve_tokenizer_path(args: argparse.Namespace) -> Path:
  if args.tokenizer_path is not None:
    return Path(args.tokenizer_path)
  return default_tokenizer_path(resolve_dataset(args.dataset))
