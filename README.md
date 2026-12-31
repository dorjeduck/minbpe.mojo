# minbpe.🔥

This project is a port of Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe) to [Mojo](https://docs.modular.com/mojo), currently in beta.

`Minbpe` implements the Byte Pair Encoding (BPE) algorithm, which is commonly used in large language models (LLMs) tokenization. For a comprehensive explanation of this project, visit its GitHub page at [https://github.com/karpathy/minbpe](https://github.com/karpathy/minbpe). Not all features of `minbpe` are available in this port.

> **Note**: This project is based on the stable Mojo 1.3 release.

## Implementation

Due to differences in language capabilities, the architecture of this port has been modified to fit the constraints and features of Mojo. While the architecture is different, the core functionalities and behaviors of the application remain the same as in the original. As Mojo's language features continue to evolve, we expect to further refine and redesign the project.

Each tokenizer comes in two versions that give the same results. `BasicTokenizer`, `RegexTokenizer` and `GPT4Tokenizer` stay close to the original code. `FastBasicTokenizer`, `FastRegexTokenizer` and `FastGPT4Tokenizer` are optimized for speed:

- Token pairs are counted in a hash table written for this purpose, not in Mojo's standard `Dict`.
- Training counts all pairs once and then only corrects the counts that a merge changes, instead of counting everything again.
- `FastBasicTokenizer` encodes the same way: it counts the pairs of the text once and goes through the merges in the order learned, instead of looking up all pairs again after every merge.
- A merge changes the list of token ids in place instead of building a new one.
- Training and the encoding of `FastBasicTokenizer` store the token ids as 32-bit integers, not as Mojo's 64-bit `Int`.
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

See [CHANGELOG.md](CHANGELOG.md).

### Remarks

- [Gregor Purdy](https://github.com/gnp) has implemented an impressive [Rust port](https://github.com/gnp/minbpe-rs) of `minbpe`, which `benchmarks/rs/` benchmarks alongside this one; see [benchmarks/benchmark.md](benchmarks/benchmark.md).

## License

MIT
