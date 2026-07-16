import mlx.core as mx
from typing import cast

from tiny_lm.tokenization.bpe import decode_ids, encode_text


def generate(model, tokenizer, start_text: str, max_new_tokens: int, temperature: float) -> str:
  model.eval()

  ids = encode_text(tokenizer, start_text)
  if not ids:
    unk_token_id = tokenizer.token_to_id("<unk>")
    unk_id = unk_token_id if unk_token_id is not None else 0
    ids = [unk_id]

  idx = mx.array([ids], dtype=mx.int32)

  for _ in range(max_new_tokens):
    idx_cond = idx[:, -model.context_size:]
    logits = model(idx_cond)
    logits = logits[:, -1, :] / temperature

    next_id = mx.random.categorical(logits, axis=-1)
    next_id = next_id.reshape(1, 1)

    idx = mx.concatenate([idx, next_id], axis=1)
    mx.eval(idx)

  generated_ids = cast(list[int], idx[0].tolist())
  return decode_ids(tokenizer, generated_ids)
