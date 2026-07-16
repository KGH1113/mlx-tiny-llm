import argparse
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
from tokenizers import Tokenizer

from tiny_lm.models.transformer import TinyTransformerLM
from tiny_lm.training.checkpointing import load_checkpoint, load_checkpoint_metadata, resolve_checkpoint_meta_path
from tiny_lm.training.generation import generate


def build_model_from_config(model_config: dict[str, Any]) -> TinyTransformerLM:
  return TinyTransformerLM(
    vocab_size=int(model_config["vocab_size"]),
    context_size=int(model_config["context_size"]),
    dim=int(model_config["dim"]),
    num_heads=int(model_config["num_heads"]),
    num_layers=int(model_config["num_layers"]),
    dropout=float(model_config["dropout"]),
  )


def load_model_and_tokenizer(checkpoint: str | Path, checkpoint_dir: Path) -> tuple[TinyTransformerLM, Tokenizer, dict[str, Any]]:
  meta_path = resolve_checkpoint_meta_path(checkpoint, checkpoint_dir)
  metadata = load_checkpoint_metadata(meta_path)
  model_config = metadata.get("model_config")
  if not isinstance(model_config, dict):
    raise ValueError(f"checkpoint model_config must be a JSON object: {meta_path}")

  tokenizer_path = metadata.get("tokenizer_path")
  if not tokenizer_path:
    raise ValueError(f"checkpoint metadata is missing tokenizer_path: {meta_path}")

  model = build_model_from_config(cast(dict[str, Any], model_config))
  mx.eval(model.parameters())
  load_checkpoint(meta_path, model)

  tokenizer = Tokenizer.from_file(str(tokenizer_path))
  return model, tokenizer, metadata


def run_generate(args: argparse.Namespace) -> None:
  model, tokenizer, metadata = load_model_and_tokenizer(
    checkpoint=args.checkpoint,
    checkpoint_dir=Path(args.checkpoint_dir),
  )

  step = metadata.get("step", "?")
  val_loss = metadata.get("val_loss", "?")
  print(f"checkpoint: {args.checkpoint} | step: {step} | val loss: {val_loss}")
  print("-" * 80)
  print(generate(
    model=model,
    tokenizer=tokenizer,
    start_text=args.prompt,
    max_new_tokens=args.generate_tokens,
    temperature=args.temperature,
  ))
  print("-" * 80)
