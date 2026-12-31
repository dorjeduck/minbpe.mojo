# Changelog

- 2026.12.31
  - `BasicTokenizer`, `RegexTokenizer` and `GPT4Tokenizer` now stay close to the original code, which makes them slower. The optimized versions from before are now `FastBasicTokenizer`, `FastRegexTokenizer` and `FastGPT4Tokenizer`
  - As in the original, `train` and `register_special_tokens` of the simple versions replace what was there before, and `decode` raises an error for an unknown id. The fast versions still add to it and skip unknown ids
  - `FastBasicTokenizer` and `FastRegexTokenizer`: training counts all pairs once and then only corrects the counts that a merge changes, instead of counting everything again. It also stores the token ids as 32-bit integers, not as Mojo's 64-bit `Int`
  - `FastBasicTokenizer`: encoding also counts all pairs once and then corrects the counts, going through the merges in the order learned. It no longer looks up all pairs again after every merge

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
