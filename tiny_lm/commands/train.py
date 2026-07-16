import argparse
from pathlib import Path


def run(args: argparse.Namespace) -> None:
  from tiny_lm.training.loop import run_train

  run_train(args)


def add_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--dataset", type=str, default=None, choices=["tinyshakespeare", "tinystories", "wikitext2", "kowiki"])
  parser.add_argument("--data-path", type=Path, default=None)
  parser.add_argument("--tokenizer-path", type=Path, default=None)
  parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
  parser.add_argument("--resume", type=str, default=None)
  parser.add_argument("--tinystories-version", type=str, default="original", choices=["original", "gpt4"])
  parser.add_argument("--dataset-limit-chars", type=int, default=None)

  parser.add_argument("--vocab-size", type=int, default=8192)
  parser.add_argument("--min-frequency", type=int, default=2)
  parser.add_argument("--retrain-tokenizer", action="store_true")

  parser.add_argument("--context-size", type=int, default=256)
  parser.add_argument("--batch-size", type=int, default=64)
  parser.add_argument("--dim", type=int, default=384)
  parser.add_argument("--heads", type=int, default=6)
  parser.add_argument("--layers", type=int, default=6)
  parser.add_argument("--dropout", type=float, default=0.1)

  parser.add_argument("--steps", type=int, default=3000)
  parser.add_argument("--eval-interval", type=int, default=250)
  parser.add_argument("--eval-iters", type=int, default=20)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--weight-decay", type=float, default=0.01)

  parser.add_argument("--prompt", type=str, default="ROMEO:")
  parser.add_argument("--generate-tokens", type=int, default=800)
  parser.add_argument("--temperature", type=float, default=0.8)
