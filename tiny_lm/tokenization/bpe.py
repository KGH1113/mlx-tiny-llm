from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


DEFAULT_TOKENIZER_PATH = Path("artifacts/tokenizers/tinyshakespeare-bpe.json")
SPECIAL_TOKENS = ["<pad>", "<unk>"]


def train_byte_level_bpe(
  text_path: Path,
  tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
  vocab_size: int = 8192,
  min_frequency: int = 2,
) -> Tokenizer:
  tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

  tokenizer = Tokenizer(BPE(unk_token="<unk>"))
  tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
  tokenizer.decoder = ByteLevelDecoder()

  trainer = BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=min_frequency,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=ByteLevel.alphabet(),
  )
  tokenizer.train([str(text_path)], trainer)
  tokenizer.save(str(tokenizer_path))
  print(f"saved tokenizer: {tokenizer_path}")
  return tokenizer


def load_or_train_tokenizer(
  text_path: Path,
  tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
  vocab_size: int = 8192,
  min_frequency: int = 2,
  retrain: bool = False,
) -> Tokenizer:
  if tokenizer_path.exists() and not retrain:
    return Tokenizer.from_file(str(tokenizer_path))

  return train_byte_level_bpe(
    text_path=text_path,
    tokenizer_path=tokenizer_path,
    vocab_size=vocab_size,
    min_frequency=min_frequency,
  )


def encode_text(tokenizer: Tokenizer, text: str) -> list[int]:
  return list(tokenizer.encode(text).ids)


def decode_ids(tokenizer: Tokenizer, token_ids: list[int]) -> str:
  return tokenizer.decode(token_ids)
