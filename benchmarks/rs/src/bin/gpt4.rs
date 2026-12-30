//! Reference benchmark for the pretrained GPT-4 tokenizer of minbpe-rs.
//!
//! A program of its own because compiling it into main.rs changes how the
//! compiler inlines the code shared by all tokenizers, which made the Basic
//! benchmark there 2.4x slower.
//!
//!     cargo run --release --manifest-path benchmarks/rs/Cargo.toml --bin gpt4

use std::fs;
use std::time::{Duration, Instant};

use minbpe::{GPT4Tokenizer, Tokenizer};

const TEST_ROUNDS: u32 = 10;
const WARMUP_ROUNDS: u32 = 2;

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/taylorswift.txt");
const RESULTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/results/rust_gpt4.json"
);

/// Time load/encode/decode, averaged over `TEST_ROUNDS` timed rounds.
///
/// Loading is the constructor, which recovers the merges. After the warmup the
/// raw merge data is already in memory, in all three implementations.
fn benchmark(text: &str) -> [f64; 3] {
    let mut tokenizer = GPT4Tokenizer::new();
    for _ in 0..WARMUP_ROUNDS {
        tokenizer = GPT4Tokenizer::new();
        let warm = tokenizer.encode(text);
        std::hint::black_box(tokenizer.decode(&warm));
    }

    let mut t1 = Duration::ZERO;
    for _ in 0..TEST_ROUNDS {
        let s1 = Instant::now();
        let loaded = GPT4Tokenizer::new();
        t1 += s1.elapsed();
        tokenizer = loaded;
    }

    let mut encoded = Vec::new();
    let mut t2 = Duration::ZERO;
    for _ in 0..TEST_ROUNDS {
        let s2 = Instant::now();
        encoded = tokenizer.encode(text);
        t2 += s2.elapsed();
    }

    let mut t3 = Duration::ZERO;
    for _ in 0..TEST_ROUNDS {
        let s3 = Instant::now();
        std::hint::black_box(tokenizer.decode(&encoded));
        t3 += s3.elapsed();
    }

    let rounds = f64::from(TEST_ROUNDS);
    [
        t1.as_secs_f64() / rounds,
        t2.as_secs_f64() / rounds,
        t3.as_secs_f64() / rounds,
    ]
}

fn main() {
    let text = fs::read_to_string(CORPUS)
        .unwrap_or_else(|e| panic!("cannot read {CORPUS}: {e}"));

    let r = benchmark(&text);
    let total = r.iter().sum::<f64>();

    println!("-------------------------------------------------------------");
    println!("Benchmark results for GPT-4 Tokenizer\n");
    println!("Average loading time: {} seconds", r[0]);
    println!("Average encoding time: {} seconds", r[1]);
    println!("Average decoding time: {} seconds\n", r[2]);
    println!("Sum: {total} seconds");
    println!("-------------------------------------------------------------");

    let json = format!(
        "{{\n\t\"gpt4\": {{\n\t\t\"loading_time\": {},\n\t\t\"encoding_time\": {},\n\
         \t\t\"decoding_time\": {},\n\t\t\"total_time\": {}\n\t}}\n}}",
        r[0], r[1], r[2], total
    );
    fs::write(RESULTS, json).expect("cannot write rust_gpt4.json");
}
