import argparse


def run(args: argparse.Namespace) -> None:
  from tiny_lm.benchmarks.mlx_stress import run_benchmark

  run_benchmark(args)


def add_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--size", type=int, default=8192)
  parser.add_argument("--iters", type=int, default=20)
  parser.add_argument("--dtype", type=str, default="float32", choices=["float16", "float32", "bfloat16"])
