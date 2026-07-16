import argparse
from pathlib import Path


def run(args: argparse.Namespace) -> None:
  from tiny_lm.training.inference import run_generate

  run_generate(args)


def add_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--checkpoint", type=str, default="best")
  parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
  parser.add_argument("--prompt", type=str, default="ROMEO:")
  parser.add_argument("--generate-tokens", type=int, default=500)
  parser.add_argument("--temperature", type=float, default=0.8)

