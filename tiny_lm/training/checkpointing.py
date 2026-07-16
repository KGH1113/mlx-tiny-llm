import json
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


DEFAULT_CHECKPOINT_DIR = Path("artifacts/checkpoints")


def resolve_checkpoint_meta_path(resume: str | Path, checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR) -> Path:
  resume_path = Path(resume)
  if str(resume) in {"latest", "best"}:
    return checkpoint_dir / f"{resume}.json"
  if resume_path.suffix == "":
    return checkpoint_dir / f"{resume_path.name}.json"
  return resume_path


def weights_path_for_meta(meta_path: Path) -> Path:
  return meta_path.with_suffix(".safetensors")


def save_optimizer_state(optimizer, path: Path) -> bool:
  try:
    flat_state = cast(dict[str, Any], tree_flatten(optimizer.state, destination={}))
    mx.savez(str(path), **flat_state)
    return True
  except Exception as exc:
    print(f"warning: optimizer state was not saved: {exc}")
    return False


def load_optimizer_state(optimizer, path: Path) -> bool:
  if not path.exists():
    return False

  try:
    loaded_state = cast(dict[str, Any], mx.load(str(path)))
    flat_state = list(loaded_state.items())
    optimizer.state = tree_unflatten(flat_state)
    return True
  except Exception as exc:
    print(f"warning: optimizer state was not loaded: {exc}")
    return False


def save_checkpoint(
  name: str,
  checkpoint_dir: Path,
  model,
  optimizer,
  metadata: dict[str, Any],
) -> Path:
  checkpoint_dir.mkdir(parents=True, exist_ok=True)

  weights_path = checkpoint_dir / f"{name}.safetensors"
  optimizer_path = checkpoint_dir / f"{name}.optimizer.npz"
  meta_path = checkpoint_dir / f"{name}.json"

  model.save_weights(str(weights_path))
  optimizer_saved = save_optimizer_state(optimizer, optimizer_path)

  payload = {
    **metadata,
    "weights_path": str(weights_path),
    "optimizer_path": str(optimizer_path) if optimizer_saved else None,
    "optimizer_state_saved": optimizer_saved,
  }
  meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
  return meta_path


def load_checkpoint_metadata(meta_path: Path) -> dict[str, Any]:
  metadata = json.loads(meta_path.read_text(encoding="utf-8"))
  if not isinstance(metadata, dict):
    raise ValueError(f"checkpoint metadata must be a JSON object: {meta_path}")
  return cast(dict[str, Any], metadata)


def load_checkpoint(meta_path: Path, model, optimizer=None) -> dict[str, Any]:
  metadata = load_checkpoint_metadata(meta_path)
  weights_value = metadata.get("weights_path")
  weights_path = Path(str(weights_value)) if weights_value else weights_path_for_meta(meta_path)
  if not weights_path.exists():
    sibling_weights_path = meta_path.with_suffix(".safetensors")
    if sibling_weights_path.exists():
      weights_path = sibling_weights_path
  model.load_weights(str(weights_path))

  if optimizer is not None:
    optimizer_path = metadata.get("optimizer_path")
    optimizer_state_path = Path(str(optimizer_path)) if optimizer_path else meta_path.with_suffix(".optimizer.npz")
    if not optimizer_state_path.exists():
      sibling_optimizer_path = meta_path.with_suffix(".optimizer.npz")
      if sibling_optimizer_path.exists():
        optimizer_state_path = sibling_optimizer_path

    if optimizer_path and load_optimizer_state(optimizer, optimizer_state_path):
      print(f"loaded optimizer state: {optimizer_state_path}")
    else:
      print("warning: optimizer state unavailable; resumed with fresh optimizer state")

  return metadata
