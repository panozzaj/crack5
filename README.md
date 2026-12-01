# crack5

Cracking a SHA-256 hash whose input was described as "5 very common English words."

In a Bluesky thread about a leaked cryptography paper title, [simias posted this hash](https://bsky.app/profile/svkt.eu/post/3n3keaxmagk2c) and said the input was "5 very common English words," grammatically correct, very short, and "probably been said many times":

```
baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2
```

## How it works

The search generates 5-word phrases from a vocabulary, hashes each with SHA-256, and checks for a match. Two strategies narrow the search space:

**Brute force** (`crack5/`): Try every combination of words from a 96-word common-English list. 96^5 × 8 variants (capitalization × punctuation) = 65 billion candidates. The Rust implementation uses single-block SHA-256 compression directly (messages under 55 bytes fit in one SHA-256 block, so the streaming hasher is unnecessary).

**Bigram-guided** (`scripts/bigram_search.py`, then `crack5/` with `--bigram`): Only try word sequences where each consecutive pair appears together in natural English. Built from the [Tatoeba](https://tatoeba.org/) sentence corpus — extract which words follow which, then walk all valid 5-word chains. This cuts the search space from trillions to ~175 billion viable phrases.

The Rust bigram search found the answer in 27 minutes.

## GPU acceleration

`crack5_gpu/` is a Metal compute shader (Apple Silicon) that runs the same search on the GPU. Each thread generates a word combination and hashes it on-device with no CPU-GPU data transfer in the hot path.

Build (macOS with Apple Silicon):
```
cd crack5_gpu
swiftc -O -framework Metal -framework Foundation main.swift -o crack5_gpu
```

Run:
```
./crack5_gpu bench_words.txt          # brute force, 96 words
./crack5_gpu --bigram                 # bigram-guided, 300 words
./crack5_gpu --test                   # correctness check
./crack5_gpu --debug                  # SHA-256 test vectors
```

## Performance

Measured on Apple M3 Max (14 CPU cores, 30 GPU cores):

| Implementation | Rate | Time (96-word brute force) |
|---|---|---|
| Rust CPU (baseline) | 207 M/s | 315s |
| Rust CPU (optimized) | 435 M/s | 150s |
| Metal GPU | 1,332 M/s | 49s |

CPU optimizations: single-block `compress256`, inline padding, pre-computed word byte arrays.

GPU optimizations: direct W-array packing (no byte buffer), 4-word prefix amortization (768 hashes/thread), cheaper Ch/Maj formulas, compile-time vocabulary size via Metal function constants.

## Files

```
crack5/src/main.rs       Rust: brute-force and bigram-guided search
crack5/bench_words.txt   96 common English words (benchmark vocabulary)
crack5_gpu/sha256.metal  Metal compute shader with SHA-256
crack5_gpu/main.swift    Swift host: dispatches GPU work in batches
data/vocab_extended.txt  300-word vocabulary (common + contractions + slang)
data/bigrams.txt         27K word-pair frequencies from Tatoeba
scripts/bigram_search.py Python prototype of the bigram search (~2M/s)
```

## Building the Rust version

```
cd crack5
RUSTFLAGS="-C target-cpu=native" cargo build --release
RUSTFLAGS="-C target-cpu=native" cargo test

# Brute force with benchmark words
./target/release/crack5 bench_words.txt

# Bigram-guided search
./target/release/crack5 --bigram ../data/bigrams.txt
```
