import argparse
import time

import mlx.core as mx


def gb(bytes_value: int) -> float:
  return bytes_value / 1024 / 1024 / 1024


def run_benchmark(args: argparse.Namespace) -> None:
  dtype_map = {
    "float16": mx.float16,
    "float32": mx.float32,
    "bfloat16": mx.bfloat16,
  }

  n = args.size
  dtype = dtype_map[args.dtype]

  print("MLX matrix stress test")
  print(f"size: {n}x{n}")
  print(f"iters: {args.iters}")
  print(f"dtype: {args.dtype}")

  if hasattr(mx, "metal"):
    try:
      print(f"metal available: {mx.metal.is_available()}")
      print(f"metal info: {mx.metal.device_info()}")
    except Exception:
      pass

  mx.random.seed(42)

  print("allocating matrices...")
  a = mx.random.normal((n, n), dtype=dtype)
  b = mx.random.normal((n, n), dtype=dtype)
  c = mx.zeros((n, n), dtype=dtype)
  mx.eval(a, b, c)

  print("warming up...")
  for _ in range(3):
    c = mx.matmul(a, b)
    c = mx.tanh(c * 0.001)
    mx.eval(c)

  mx.reset_peak_memory()

  print("running...")
  start = time.perf_counter()

  for i in range(args.iters):
    c = mx.matmul(a, b)
    c = mx.matmul(c, b)
    c = mx.tanh(c * 0.0001) + mx.sin(c * 0.00001)
    mx.eval(c)

    active = mx.get_active_memory()
    peak = mx.get_peak_memory()
    cache = mx.get_cache_memory()

    print(
      f"iter {i + 1:03d}/{args.iters} | "
      f"active={gb(active):.2f}GB | "
      f"peak={gb(peak):.2f}GB | "
      f"cache={gb(cache):.2f}GB"
    )

  end = time.perf_counter()
  elapsed = end - start

  total_flops = args.iters * 2 * (2 * n ** 3)
  tflops = total_flops / elapsed / 1e12

  checksum = mx.sum(c)
  mx.eval(checksum)

  print()
  print(f"elapsed: {elapsed:.2f}s")
  print(f"approx throughput: {tflops:.2f} TFLOP/s")
  print(f"checksum: {checksum.item()}")
