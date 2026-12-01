# crack5

Cracking a SHA-256 hash whose input was described as "5 very common English words."

In a Bluesky thread about a leaked cryptography paper title, [simias posted this hash](https://bsky.app/profile/svkt.eu/post/3n3keaxmagk2c) and said the input was "5 very common English words," grammatically correct, very short, and "probably been said many times":

```
baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2
```

## Why it's hard

SHA-256 has no "getting warmer" signal. Changing one character, even `.` to `?`, completely scrambles the output. The only approach is guess-and-check: hash a candidate and compare. Even verifying a known answer is tricky — `echo "hello"` and `echo -n "hello"` produce completely different hashes because `echo` appends a trailing newline:

```
$ echo "hello" | sha256sum
5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03
$ echo -n "hello" | sha256sum
2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824
```

Even with just 5 "common" words, the search space is large: 200 common words to the fifth power is 320 billion combinations, before you consider capitalization and punctuation variants.

## What didn't work

1. **Hand-crafted guesses** (~100K): We tried hundreds of skeptical/crypto-themed phrases given the context of the discussion: "it is not that easy," "you cannot crack this hash," "five very common english words," "this is not a threat," etc. All misses, because you can't predict the exact phrasing.

2. **Corpus search** (45M): We took every 5-word sliding window from 2 million English sentences ([Tatoeba](https://tatoeba.org/) corpus). For example, "I think you are wrong about that" yields the windows "I think you are wrong," "think you are wrong about," "you are wrong about that." Each window was tested with case/punctuation variants and run through hashcat on the GPU. Exhausted the search space with no match — the exact phrase wasn't in the corpus as a contiguous window.

3. **[Brute force over top-96 English words](https://github.com/panozzaj/crack5/commit/540b38a)** (65B): The 96 most common English words (a, about, after, all, also, an, and, ... you) give 96^5 = 8.15 billion combinations. With 8 variants each (capitalized/lowercase × four punctuation), that's 65 billion candidates. A Rust program finished in 5 minutes on an M3 Max after [single-block SHA-256](https://github.com/panozzaj/crack5/commit/b62fb82) and [inline padding](https://github.com/panozzaj/crack5/commit/ca00a36) optimizations brought it to 435M hashes/sec. No match. Not all the words were in the top 96.

## What worked

**Bigram-constrained search.** Instead of trying every 5-word combination (trillions), we built a bigram model from the Tatoeba corpus: for each word, which words actually follow it in real English?

For example, "you" has 257 followers in the corpus (have, know, think, want, can, are, ...) out of 300 words in the vocabulary. "are" has 187 followers (you, the, not, a, in, ...). Most word pairs never appear together, so requiring each consecutive pair to be a real bigram prunes most of the space.

We walked all valid 5-word chains through this bigram graph. This cut the search space from 300^5 = 24 trillion to roughly 175 billion plausible chains. Each chain was tested in lowercase and with the first letter capitalized, with four suffix variants (none, `.`, `!`, `?`) — 8 hashes per chain. A Rust program with 14 parallel threads on an M3 Max found the answer in 27 minutes.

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
