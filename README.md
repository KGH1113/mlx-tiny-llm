# tiny-lm

Tiny MLX language model training with Byte-level BPE tokenization, latest checkpoints, and best validation-loss checkpoints.

## Structure

```text
tiny_lm/
  cli.py
  commands/       # argparse subcommands with lazy runtime imports
  corpora/        # dataset download/load/split
  tokenization/   # Byte-level BPE training and encoding
  models/         # transformer model definitions
  training/       # batches, generation, checkpointing, training loop
  benchmarks/     # MLX stress benchmark workloads
```

## Usage

Train:

```bash
python -m tiny_lm train
```

Train on TinyStories:

```bash
python -m tiny_lm train --dataset tinystories --dataset-limit-chars 5000000
```

Train on the GPT-4 TinyStories variant:

```bash
python -m tiny_lm train --dataset tinystories --tinystories-version gpt4
```

Train on WikiText-2 raw:

```bash
python -m tiny_lm train --dataset wikitext2 --retrain-tokenizer
```

WikiText-2 uses Hugging Face parquet files, so install project dependencies first if `pyarrow` is missing:

```bash
pip install -e .
```

Train on Korean Wikipedia:

```bash
python -m tiny_lm train \
  --dataset kowiki \
  --checkpoint-dir artifacts/checkpoints-kowiki \
  --tokenizer-path artifacts/tokenizers/kowiki-bpe.json \
  --dataset-limit-chars 50000000 \
  --retrain-tokenizer
```

Run a short smoke train:

```bash
python -m tiny_lm train --steps 2 --eval-interval 1 --eval-iters 1 --batch-size 4 --context-size 16 --dim 32 --heads 4 --layers 1 --vocab-size 512
```

Resume from the latest checkpoint:

```bash
python -m tiny_lm train --resume latest --steps 3 --eval-interval 1 --eval-iters 1
```

Generate from the best checkpoint:

```bash
python -m tiny_lm generate --checkpoint best --prompt "ROMEO:" --generate-tokens 500
```

Run the MLX benchmark:

```bash
python -m tiny_lm benchmark --size 512 --iters 1
```

Artifacts are written under `artifacts/`:

- `artifacts/tokenizers/tinyshakespeare-bpe.json`
- `artifacts/checkpoints/latest.safetensors`
- `artifacts/checkpoints/latest.json`
- `artifacts/checkpoints/best.safetensors`
- `artifacts/checkpoints/best.json`
