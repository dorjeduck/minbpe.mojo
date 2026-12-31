# Benchmarks

## What this is

`minbpe` has been ported to several languages. This directory runs the *same*
workload against three of them so the numbers are at least comparable to each
other:

| | implementation | version |
|---|---|---|
| Mojo | this repository | Mojo 1.3.0 (`421b1046`) |
| Python | [karpathy/minbpe](https://github.com/karpathy/minbpe) — the original | commit `1acefe8`, CPython 3.14.7, `regex` 2026.7.19 |
| Rust | [gnp/minbpe-rs](https://github.com/gnp/minbpe-rs) by Gregor Purdy | rev `b69dfa9`, rustc 1.101.0, release + LTO |

The workload is the one from the original repository: train a 512 token
vocabulary on the text of Taylor Swift's Wikipedia page
(`tests/taylorswift.txt`, 186 KB), then encode and decode that same text. Both
tokenizers are measured, `BasicTokenizer` and `RegexTokenizer`, and the three
phases are timed separately.

Each figure is the mean of **10 timed rounds after 2 warmup rounds**. Every
training round runs on a freshly constructed tokenizer, because `train` of the
`Fast` tokenizers appends to the merge rules rather than replacing them —
reusing one tokenizer would accumulate 256 extra rules per round and quietly
inflate both training and encoding.

Measured on a **MacBook Pro (Mac14,9), Apple M2 Pro, 10 cores (6P + 4E), 16 GB,
macOS 27.3.1**.

One machine, one input, one vocabulary size, three independently written
programs, all single-threaded. Just an orientation, not a fully blown benchmark. 

## Running them

The Mojo benchmark runs in the default environment:

```bash
pixi run bench            # writes benchmarks/results/mojo.json and mojo_fast.json
```

The two reference benchmarks live in a separate pixi environment:

```bash
pixi run -e bench setup-reference   # clones minbpe into ./.reference
pixi run -e bench bench-python      # writes benchmarks/results/python.json
pixi run -e bench bench-rust        # writes benchmarks/results/rust.json
```

Notes:

- `bench-rust` needs a **system `cargo`** — the Rust toolchain is deliberately
  not pulled into the pixi environment. The crate in `rs/` fetches minbpe-rs
  from git at a pinned revision.
- `setup-reference` is needed only for `bench-python`. The Python original has
  no packaging metadata upstream, so it cannot be `pip install`ed; the script
  looks for it as an importable module, then `$MINBPE_PATH`, then
  `<repo>/.reference/minbpe`.
- `bench-rust` runs two programs. Rust's GPT-4 benchmark is one of its own and
  writes `results/rust_gpt4.json`, because compiling it into the main program
  changes how the shared code is optimized and made Basic 2.4x slower there.
- All three resolve paths relative to their own source file, so they can be run
  from any working directory.

To change the round counts, edit `TEST_ROUNDS` / `WARMUP_ROUNDS` at the top of
`benchmark.mojo`, `benchmark.py`, `rs/src/main.rs` and `rs/src/bin/gpt4.rs` —
they must match across all of them for the comparison to hold.

## Results

Times in seconds, lower is better. The last two columns are how many times
faster Mojo is than the other two; below 1.00x means Mojo is slower.

All three stay close to the original code. The optimized Mojo version has its own
table [below](#fast-version).

| | Python | Rust | Mojo | Mojo vs Python | Mojo vs Rust |
|---|---:|---:|---:|---:|---:|
| Basic — training | 3.8841 | 0.3090 | 0.2744 | 14.2x | 1.13x |
| Basic — encoding | 4.0298 | 0.3240 | 0.2861 | 14.1x | 1.13x |
| Basic — decoding | 0.0040 | 0.0028 | 0.0011 | 3.8x | 2.64x |
| Basic — total | 7.9179 | 0.6358 | 0.5615 | 14.1x | 1.13x |
| Regex — training | 6.0161 | 0.4605 | 0.9660 | 6.2x | 0.48x |
| Regex — encoding | 0.1651 | 0.0366 | 0.0606 | 2.7x | 0.60x |
| Regex — decoding | 0.0050 | 0.0018 | 0.0010 | 4.8x | 1.70x |
| Regex — total | 6.1863 | 0.4989 | 1.0277 | 6.0x | 0.49x |
| Overall | 14.1042 | 1.1347 | 1.5893 | 8.9x | 0.71x |

### GPT4Tokenizer

The `GPT4Tokenizer` is pretrained, so there is nothing to train and it is not
part of the overall time above. Loading is the constructor, which recovers the
100,000 merges from the raw merge data. That data is already in memory after the
warmup, in all three implementations. The text is the same.

| | Python | Rust | Mojo | Mojo vs Python | Mojo vs Rust |
|---|---:|---:|---:|---:|---:|
| GPT-4 — loading | 0.6479 | 0.2130 | 0.1495 | 4.3x | 1.42x |
| GPT-4 — encoding | 0.2126 | 0.0555 | 0.0668 | 3.2x | 0.83x |
| GPT-4 — decoding | 0.0074 | 0.0040 | 0.0012 | 6.4x | 3.45x |

### Per-phase comparison

![Benchmark comparison](results/comparison.svg)

Regenerate with `pixi run chart` after re-running the benchmarks.

### Fast version

`FastBasicTokenizer`, `FastRegexTokenizer` and `FastGPT4Tokenizer` give the same
results with code that is optimized for speed. The
[README](../README.md#implementation) lists what is different.

| | Mojo (s) | Mojo Fast (s) | Speedup |
|---|---:|---:|---:|
| Basic — training | 0.2744 | 0.0281 | 9.8x |
| Basic — encoding | 0.2861 | 0.0262 | 10.9x |
| Basic — decoding | 0.0011 | 0.0004 | 2.8x |
| Regex — training | 0.9660 | 0.0571 | 16.9x |
| Regex — encoding | 0.0606 | 0.0173 | 3.5x |
| Regex — decoding | 0.0010 | 0.0004 | 2.6x |
| GPT-4 — loading | 0.1495 | 0.0937 | 1.6x |
| GPT-4 — encoding | 0.0668 | 0.0180 | 3.7x |
| GPT-4 — decoding | 0.0012 | 0.0005 | 2.3x |

The raw figures are in `results/{mojo,mojo_fast,python,rust}.json`, regenerated by the
commands above.
