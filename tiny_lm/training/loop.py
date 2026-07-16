import argparse
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from tiny_lm.corpora.registry import prepare_dataset, resolve_dataset, resolve_tokenizer_path
from tiny_lm.corpora.tiny_shakespeare import load_text, split_token_ids
from tiny_lm.tokenization.bpe import encode_text, load_or_train_tokenizer
from tiny_lm.training.batch import get_batch
from tiny_lm.training.checkpointing import (
  load_checkpoint,
  load_checkpoint_metadata,
  resolve_checkpoint_meta_path,
  save_checkpoint,
)
from tiny_lm.training.generation import generate
from tiny_lm.training.inference import build_model_from_config


def loss_fn(model, x, y):
  logits = model(x)
  b, t, v = logits.shape

  logits = logits.reshape(b * t, v)
  targets = y.reshape(b * t)

  return mx.mean(nn.losses.cross_entropy(logits, targets))


def estimate_loss(model, train_data, val_data, batch_size: int, context_size: int, eval_iters: int) -> dict[str, float]:
  model.eval()
  losses = {}

  for split, data in [("train", train_data), ("val", val_data)]:
    total = 0.0

    for _ in range(eval_iters):
      x, y = get_batch(data, batch_size, context_size)
      loss = loss_fn(model, x, y)
      mx.eval(loss)
      total += loss.item()

    losses[split] = total / eval_iters

  model.train()
  return losses


def build_model_config(args: argparse.Namespace, vocab_size: int) -> dict[str, Any]:
  return {
    "vocab_size": vocab_size,
    "context_size": args.context_size,
    "dim": args.dim,
    "num_heads": args.heads,
    "num_layers": args.layers,
    "dropout": args.dropout,
  }


def run_train(args: argparse.Namespace) -> None:
  checkpoint_dir = Path(args.checkpoint_dir)

  resume_metadata = None
  if args.resume:
    resume_meta_path = resolve_checkpoint_meta_path(args.resume, checkpoint_dir)
    resume_metadata = load_checkpoint_metadata(resume_meta_path)
    if args.dataset is None:
      args.dataset = str(resume_metadata.get("dataset", resolve_dataset(None)))
    if args.data_path is None and resume_metadata.get("data_path"):
      args.data_path = Path(str(resume_metadata["data_path"]))
    if args.tokenizer_path is None and resume_metadata.get("tokenizer_path"):
      args.tokenizer_path = Path(str(resume_metadata["tokenizer_path"]))
    if args.dataset_limit_chars is None and resume_metadata.get("dataset_limit_chars") is not None:
      args.dataset_limit_chars = int(resume_metadata["dataset_limit_chars"])

  args.dataset = resolve_dataset(args.dataset)
  if args.dataset_limit_chars is None:
    args.dataset_limit_chars = 0
  data_path = prepare_dataset(args)
  tokenizer_path = resolve_tokenizer_path(args)

  if resume_metadata is not None:
    tokenizer_path = Path(resume_metadata["tokenizer_path"])
    print(f"resuming from: {resume_meta_path}")

  text = load_text(data_path)
  tokenizer_train_path = data_path
  if args.dataset_limit_chars > 0:
    text = text[:args.dataset_limit_chars]
    tokenizer_train_path = data_path.with_name(f"{data_path.stem}.limit-{args.dataset_limit_chars}{data_path.suffix}")
    if not tokenizer_train_path.exists() or args.retrain_tokenizer:
      tokenizer_train_path.write_text(text, encoding="utf-8")
    print(f"using first {len(text):,} characters from {data_path}")

  tokenizer = load_or_train_tokenizer(
    text_path=tokenizer_train_path,
    tokenizer_path=tokenizer_path,
    vocab_size=args.vocab_size,
    min_frequency=args.min_frequency,
    retrain=args.retrain_tokenizer,
  )
  token_ids = encode_text(tokenizer, text)
  train_data, val_data = split_token_ids(token_ids)

  model_config = (
    resume_metadata["model_config"]
    if resume_metadata is not None
    else build_model_config(args, tokenizer.get_vocab_size())
  )

  print(f"dataset tokens: {len(train_data) + len(val_data):,}")
  print(f"vocab size: {model_config['vocab_size']}")
  print(f"device info: {mx.device_info()}")

  model = build_model_from_config(model_config)
  mx.eval(model.parameters())

  optimizer = optim.AdamW(
    learning_rate=args.lr,
    weight_decay=args.weight_decay,
  )

  start_step = 0
  best_val_loss = float("inf")
  if resume_metadata is not None:
    load_checkpoint(resolve_checkpoint_meta_path(args.resume, checkpoint_dir), model, optimizer)
    start_step = int(resume_metadata.get("step", 0))
    best_val_loss = float(resume_metadata.get("best_val_loss", best_val_loss))

  loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

  print("training...")
  start = time.perf_counter()

  final_step = args.steps
  if start_step >= final_step:
    print(f"checkpoint is already at step {start_step}; increase --steps to continue")

  for step in range(start_step + 1, final_step + 1):
    context_size = int(model_config["context_size"])
    x, y = get_batch(train_data, args.batch_size, context_size)

    loss, grads = loss_and_grad_fn(model, x, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss)

    if step == 1 or step % args.eval_interval == 0 or step == final_step:
      elapsed = time.perf_counter() - start
      losses = estimate_loss(
        model,
        train_data,
        val_data,
        args.batch_size,
        context_size,
        args.eval_iters,
      )

      is_best = losses["val"] < best_val_loss
      if is_best:
        best_val_loss = losses["val"]

      metadata = {
        "step": step,
        "train_loss": losses["train"],
        "val_loss": losses["val"],
        "best_val_loss": best_val_loss,
        "model_config": model_config,
        "dataset": args.dataset,
        "dataset_limit_chars": args.dataset_limit_chars,
        "data_path": str(data_path),
        "tokenizer_path": str(tokenizer_path),
        "optimizer_config": {
          "name": "AdamW",
          "learning_rate": args.lr,
          "weight_decay": args.weight_decay,
        },
      }
      latest_path = save_checkpoint("latest", checkpoint_dir, model, optimizer, metadata)
      if is_best:
        save_checkpoint("best", checkpoint_dir, model, optimizer, metadata)

      print(
        f"step {step:05d} | "
        f"train loss {losses['train']:.4f} | "
        f"val loss {losses['val']:.4f} | "
        f"best val {best_val_loss:.4f} | "
        f"checkpoint {latest_path} | "
        f"elapsed {elapsed:.1f}s"
      )

  print()
  print("sample:")
  print("-" * 80)
  print(generate(
    model=model,
    tokenizer=tokenizer,
    start_text=args.prompt,
    max_new_tokens=args.generate_tokens,
    temperature=args.temperature,
  ))
  print("-" * 80)
