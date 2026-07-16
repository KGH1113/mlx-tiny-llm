import mlx.core as mx
import numpy as np
from numpy.typing import NDArray


def get_batch(data: NDArray[np.int32], batch_size: int, context_size: int):
  ix = np.random.randint(0, len(data) - context_size - 1, size=(batch_size,))
  x = np.stack([data[i:i + context_size] for i in ix])
  y = np.stack([data[i + 1:i + context_size + 1] for i in ix])
  return mx.array(x), mx.array(y)
