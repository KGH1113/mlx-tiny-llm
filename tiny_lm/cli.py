import argparse

from tiny_lm.commands import benchmark, generate, train


def main() -> None:
  parser = argparse.ArgumentParser(prog="tiny-lm")
  subparsers = parser.add_subparsers(dest="command", required=True)

  train_parser = subparsers.add_parser("train", help="train a tiny MLX language model")
  train.add_arguments(train_parser)
  train_parser.set_defaults(func=train.run)

  benchmark_parser = subparsers.add_parser("benchmark", help="run an MLX matrix stress test")
  benchmark.add_arguments(benchmark_parser)
  benchmark_parser.set_defaults(func=benchmark.run)

  generate_parser = subparsers.add_parser("generate", help="generate text from a checkpoint")
  generate.add_arguments(generate_parser)
  generate_parser.set_defaults(func=generate.run)

  args = parser.parse_args()
  args.func(args)
