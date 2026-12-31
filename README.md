# minbpe.🔥

This project is a port of Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe) to [Mojo](https://docs.modular.com/mojo), currently in beta.

`Minbpe` implements the Byte Pair Encoding (BPE) algorithm, which is commonly used in large language models (LLMs) tokenization. For a comprehensive explanation of this project, visit its GitHub page at [https://github.com/karpathy/minbpe](https://github.com/karpathy/minbpe). Not all features of `minbpe` are available in this port.

> **Note**: This project is based on the stable Mojo 1.3 release.

## Implementation

Due to differences in language capabilities, the architecture of this port has been modified to fit the constraints and features of Mojo. While the architecture is different, the core functionalities and behaviors of the application remain the same as in the original. As Mojo's language features continue to evolve, we expect to further refine and redesign the project.

Each tokenizer comes in two versions that give the same results. `BasicTokenizer`, `RegexTokenizer` and `GPT4Tokenizer` stay close to the original code. `FastBasicTokenizer`, `FastRegexTokenizer` and `FastGPT4Tokenizer` are optimized for speed:

- Token pairs are counted in a hash table written for this purpose, not in Mojo's standard `Dict`.
- A merge changes the list of token ids in place instead of building a new one.
- `RegexTokenizer` splits the text into many small pieces. For training, `FastRegexTokenizer` keeps them all in one long list instead of one list per piece.
- The vocabulary is a list, not a `Dict`.

## Available Tokenizer

Tokenizers in `minbpe.mojo` are implemented by confirming to the `Tokenizer` trait, which defines the required methods around tokenization processes.

- **BasicTokenizer**: Implements the BasicTokenizer, the simplest implementation of the BPE algorithm that runs directly on text.
- **RegexTokenizer**: Implements the RegexTokenizer that further splits the input text by a regex pattern, which is a preprocessing stage that splits up the input text by categories (think: letters, numbers, punctuation) before tokenization. This ensures that no merges will happen across category boundaries. This was introduced in the GPT-2 paper and continues to be in use as of GPT-4. This class also handles special tokens, if any.
- **GPT4Tokenizer**: Implements the GPT4Tokenizer, a light wrapper around the RegexTokenizer that reproduces the tokenization of GPT-4 (`cl100k_base` in [tiktoken](https://github.com/openai/tiktoken)). It is pretrained: the merges come from the `tiktoken` package, which downloads them on first use, and it cannot be trained, saved or loaded.
- **FastBasicTokenizer**, **FastRegexTokenizer**, **FastGPT4Tokenizer**: the same three tokenizers with the same methods, optimized for speed.

## Quick Start

- If you don't have it, install [pixi](https://pixi.sh/latest/):
- Run `pixi shell` within the root of the cloned repository to install the project's dependencies (Mojo 1.3), and to activate the project's virtual environment in which you can run the mojo apps.

The [quick start](https://github.com/karpathy/minbpe?tab=readme-ov-file#quick-start) example from `minbpe` can be implement with `minbpe.mojo` as follows:

 ```python
from mojobpe import Tokenizer,BasicTokenizer
from mojobpe.utils.tat import print_list_int

def main() raises:
    var text = "aaabdaaabac"

    var tokenizer = BasicTokenizer()
    tokenizer.train(text, 256 + 3) # 256 are the byte tokens, then do 3 merges
    print_list_int(tokenizer.encode(text))
    # [258, 100, 258, 97, 99]

    print(tokenizer.decode([258, 100, 258, 97, 99]))
    # aaabdaaabac

    tokenizer.save("toy")
    # writes toy.model (for loading) 
```

## Benchmarks

See [benchmarks/benchmark.md](benchmarks/benchmark.md) for a comparison against Karpathy's Python `minbpe` and Gregor Purdy's Rust port.

## Training

`train.mojo` is a Mojo port of `train.py` from the original repository and writes the model files in `models/`:

```bash
pixi run train
```

## Tests

```bash
pixi run test
```

## Changelog

- 2026.12.31
  - `BasicTokenizer`, `RegexTokenizer` and `GPT4Tokenizer` now stay close to the original code, which makes them slower. The optimized versions from before are now `FastBasicTokenizer`, `FastRegexTokenizer` and `FastGPT4Tokenizer`
  - As in the original, `train` and `register_special_tokens` of the simple versions replace what was there before, and `decode` raises an error for an unknown id. The fast versions still add to it and skip unknown ids

- 2026.12.30
  - Update to Mojo 1.3
  - Added the `GPT4Tokenizer`, which makes `tiktoken` a regular dependency
  - `train.mojo` reports fractions of a second instead of rounding down to 0

  Correctness:
  - Encoding no longer ignores merge rules with ids of 100000 and above
  - `RegexTokenizer.save` writes the pattern in use, so one given to `set_pattern` survives `save` and `load`

  Performance (overall 0.70s to 0.27s, now 4.2x faster than the Rust port):
  - `PairTable`, a small hash table that maps id pairs to integers, replaces `Dict` for counting pairs and looking up merge rules
  - `RegexTokenizer` trains on one id list with separators between the text chunks, instead of one list per chunk

- 2026.08.22
  - Update to Mojo 1.0
  - Replaced the vendored `CompactDict` copy with the Mojo standard library's `Dict` and `Set`
  - Added a test suite (`tests/test_minbpe.mojo`, `pixi run test`)
  - Added `benchmarks/`, which runs the same workload against Karpathy's Python `minbpe` and Gregor Purdy's Rust port ([benchmarks/benchmark.md](benchmarks/benchmark.md))

  Correctness:
  - Merge tie-breaks were resolved incorrectly by the vendored counter; training output now matches the reference `minbpe` implementation exactly
  - Decoding was lossy for non-ASCII: the vocab now stores raw bytes, so multi-byte codepoints survive a round-trip
  - `load` replays merges into the vocab, so a loaded tokenizer can decode and not just encode
  - `save`/`load` take a file prefix and append `.model` again, as `minbpe` does
  - `set_pattern` compiles the pattern it is given rather than the compile-time default
  - `RegexTokenizer.clear` keeps the split pattern, so the tokenizer can still be trained afterwards
  - `ALLOWED_SPECIAL="none_raise"` raises instead of printing a warning
  - `train` raises a descriptive error when `vocab_size` exceeds what the text supports, instead of reading out of bounds
  - Removed `BasicTokenizer.register_special_tokens`, which accepted tokens and silently dropped them

  Performance (overall 1.27s to 0.85s, now 1.4x faster than the Rust port):
  - Decoding no longer copies each token out of the vocab dictionary
  - The hot loops key on a packed pair instead of hashing `IDPair`
  - `PairCounts` replaces the pair `Counter`, halving the hash probes when counting and removing them from the maximum scan

- 2025.08.07
  - Update to Mojo 25.5
- 2024.10.09
  - Update to Mojo 24.5
- 2024.06.07
  - Update to Mojo 24.4
  - Performance improvements thanks to new features of [CompactDict](https://github.com/mzaks/compact-dict)
- 2024.05.14
  - Status: Beta
  - Performance improvements
- 2024.05.12
  - Switch to [MoString](https://github.com/dorjeduck/mostring) for String concatenation
- 2024.05.04
  - Initial repository setup and commit.

### Remarks

- [Gregor Purdy](https://github.com/gnp) has implemented an impressive [Rust port](https://github.com/gnp/minbpe-rs) of `minbpe`, which `benchmarks/rs/` benchmarks alongside this one; see [benchmarks/benchmark.md](benchmarks/benchmark.md).

## License

MIT
