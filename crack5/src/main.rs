use sha2::block_api::compress256;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// SHA-256 initial state
const H: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Single-block SHA-256 for messages <= 55 bytes.
/// All our candidates fit this (5 short words + spaces + punct < 55 bytes).
/// Returns the first 4 bytes of the hash as u32 and the full 32-byte hash.
#[inline(always)]
fn sha256_single_block(msg: &[u8]) -> [u32; 8] {
    debug_assert!(msg.len() <= 55, "message too long for single-block SHA-256");

    // Pad message into a single 64-byte block:
    // [message bytes] [0x80] [zeros...] [64-bit big-endian bit length]
    let mut block = [0u8; 64];
    block[..msg.len()].copy_from_slice(msg);
    block[msg.len()] = 0x80;
    let bit_len = (msg.len() as u64) * 8;
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());

    let mut state = H;
    compress256(&mut state, &[block]);
    state
}

/// Check if hash state matches target (first 4 bytes fast-path, then full)
#[inline(always)]
fn check_hash(state: &[u32; 8], target_prefix: u32, target_words: &[u32; 8]) -> bool {
    if state[0] != target_prefix {
        return false;
    }
    state == target_words
}

/// Convert 32-byte target hash to 8 u32s (big-endian)
fn target_to_words(target: &[u8]) -> [u32; 8] {
    let mut words = [0u32; 8];
    for i in 0..8 {
        words[i] = u32::from_be_bytes([
            target[i*4], target[i*4+1], target[i*4+2], target[i*4+3]
        ]);
    }
    words
}

/// Pre-computed word as bytes
struct WordBytes {
    bare: Vec<u8>,
    spaced: Vec<u8>,
    capitalized_first: Option<u8>, // uppercase version of first byte, if different
}

fn prepare_words(words: &[String]) -> Vec<WordBytes> {
    words.iter().map(|w| {
        let bare = w.as_bytes().to_vec();
        let mut spaced = vec![b' '];
        spaced.extend_from_slice(&bare);
        let capitalized_first = if bare[0].is_ascii_lowercase() {
            Some(bare[0].to_ascii_uppercase())
        } else {
            None
        };
        WordBytes { bare, spaced, capitalized_first }
    }).collect()
}

fn brute_force(words: &[String], target: &[u8]) {
    let n = words.len();
    let suffixes: &[&[u8]] = &[b"", b".", b"!", b"?"];
    let total: u64 = (n as u64).pow(5) * (suffixes.len() as u64) * 2;
    let prepared = prepare_words(words);

    let target_words = target_to_words(target);
    let target_prefix = target_words[0];

    println!("Brute force: {} words, {} total candidates", n, total);
    println!("Using {} threads", rayon::current_num_threads());

    let start = Instant::now();
    let found = AtomicBool::new(false);
    let counter = AtomicU64::new(0);

    (0..n).into_par_iter().for_each(|a| {
        if found.load(Ordering::Relaxed) { return; }

        // block is the full SHA-256 padded block. Message goes in [0..55],
        // padding (0x80 + zeros + 8-byte length) is maintained inline.
        let mut block = [0u8; 64];
        let mut local_count: u64 = 0;
        let wa = &prepared[a];
        let mut prev_msg_len: usize = 0;

        for b in 0..n {
            let wb = &prepared[b];
            for c in 0..n {
                if found.load(Ordering::Relaxed) { return; }
                let wc = &prepared[c];

                let mut prefix_len = wa.bare.len();
                block[..prefix_len].copy_from_slice(&wa.bare);
                block[prefix_len..prefix_len + wb.spaced.len()].copy_from_slice(&wb.spaced);
                prefix_len += wb.spaced.len();
                block[prefix_len..prefix_len + wc.spaced.len()].copy_from_slice(&wc.spaced);
                prefix_len += wc.spaced.len();

                for d in 0..n {
                    let wd = &prepared[d];
                    let pd_len = prefix_len + wd.spaced.len();
                    block[prefix_len..pd_len].copy_from_slice(&wd.spaced);

                    for e in 0..n {
                        let we = &prepared[e];
                        let pe_len = pd_len + we.spaced.len();
                        block[pd_len..pe_len].copy_from_slice(&we.spaced);

                        for suf in suffixes {
                            let msg_len = pe_len + suf.len();
                            block[pe_len..msg_len].copy_from_slice(suf);

                            // Update padding only when message length changes
                            if msg_len != prev_msg_len {
                                if prev_msg_len > 0 && prev_msg_len < 56 {
                                    block[prev_msg_len] = 0; // clear old 0x80
                                }
                                block[msg_len] = 0x80;
                                block[56..64].copy_from_slice(&((msg_len as u64 * 8).to_be_bytes()));
                                prev_msg_len = msg_len;
                            }

                            // Hash lowercase
                            let mut state = H;
                            compress256(&mut state, &[block]);
                            local_count += 1;
                            if check_hash(&state, target_prefix, &target_words) {
                                let text = std::str::from_utf8(&block[..msg_len]).unwrap_or("???");
                                println!("\nFOUND: '{}' after {:.1}s", text, start.elapsed().as_secs_f64());
                                found.store(true, Ordering::Relaxed);
                                return;
                            }

                            // Capitalized first word variant
                            if let Some(cap) = wa.capitalized_first {
                                block[0] = cap;
                                let mut state = H;
                                compress256(&mut state, &[block]);
                                local_count += 1;
                                if check_hash(&state, target_prefix, &target_words) {
                                    let text = std::str::from_utf8(&block[..msg_len]).unwrap_or("???");
                                    println!("\nFOUND: '{}' after {:.1}s", text, start.elapsed().as_secs_f64());
                                    found.store(true, Ordering::Relaxed);
                                    return;
                                }
                                block[0] = wa.bare[0];
                            } else {
                                local_count += 1;
                            }
                        }
                    }
                    // Clear word_e + suffix area for next d iteration
                    for i in pd_len..56 { block[i] = 0; }
                    prev_msg_len = 0;
                }
            }
        }
        let prev = counter.fetch_add(local_count, Ordering::Relaxed);
        let done = prev + local_count;
        let elapsed = start.elapsed().as_secs_f64();
        let rate = done as f64 / elapsed;
        let eta = (total - done) as f64 / rate;
        eprintln!("  word[{}]={:?} done  {}M / {}M ({:.1}%)  {:.1}M/s  ETA {:.0}s",
            a, words[a], done / 1_000_000, total / 1_000_000,
            100.0 * done as f64 / total as f64, rate / 1e6, eta);
    });

    if !found.load(Ordering::Relaxed) {
        let elapsed = start.elapsed().as_secs_f64();
        let done = counter.load(Ordering::Relaxed);
        let rate = done as f64 / elapsed;
        println!("\nExhausted {} candidates in {:.1}s ({:.1}M/s), no match", done, elapsed, rate / 1e6);
    }
}

fn bigram_search(bigram_file: &str, target: &[u8]) {
    let content = fs::read_to_string(bigram_file).expect("can't read bigram file");
    let mut followers: HashMap<String, Vec<String>> = HashMap::new();
    for line in content.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            followers.entry(parts[0].to_string())
                .or_default()
                .push(parts[1].to_string());
        }
    }

    let starters: Vec<String> = {
        let mut v: Vec<String> = followers.keys().cloned().collect();
        v.sort();
        v
    };

    let suffixes: &[&[u8]] = &[b"", b".", b"!", b"?"];
    let target_words = target_to_words(target);
    let target_prefix = target_words[0];

    println!("Bigram search: {} starting words, avg {:.1} followers",
        starters.len(),
        followers.values().map(|v| v.len()).sum::<usize>() as f64 / followers.len() as f64);
    println!("Using {} threads", rayon::current_num_threads());

    let start = Instant::now();
    let found = AtomicBool::new(false);
    let counter = AtomicU64::new(0);

    starters.par_iter().enumerate().for_each(|(idx, w1)| {
        if found.load(Ordering::Relaxed) { return; }
        let mut buf = [0u8; 64];
        let mut local_count: u64 = 0;

        let w1b = w1.as_bytes();
        let w1_cap = if w1b[0].is_ascii_lowercase() { Some(w1b[0].to_ascii_uppercase()) } else { None };

        let empty = vec![];
        let f1 = followers.get(w1).unwrap_or(&empty);
        for w2 in f1 {
            if found.load(Ordering::Relaxed) { return; }
            let f2 = followers.get(w2).unwrap_or(&empty);
            for w3 in f2 {
                if found.load(Ordering::Relaxed) { return; }
                let f3 = followers.get(w3).unwrap_or(&empty);

                let w2b = w2.as_bytes();
                let w3b = w3.as_bytes();
                let mut plen = w1b.len();
                buf[..plen].copy_from_slice(w1b);
                buf[plen] = b' '; plen += 1;
                buf[plen..plen+w2b.len()].copy_from_slice(w2b); plen += w2b.len();
                buf[plen] = b' '; plen += 1;
                buf[plen..plen+w3b.len()].copy_from_slice(w3b); plen += w3b.len();

                for w4 in f3 {
                    if found.load(Ordering::Relaxed) { return; }
                    let w4b = w4.as_bytes();
                    let mut p4 = plen;
                    buf[p4] = b' '; p4 += 1;
                    buf[p4..p4+w4b.len()].copy_from_slice(w4b); p4 += w4b.len();

                    let f4 = followers.get(w4).unwrap_or(&empty);
                    for w5 in f4 {
                        let w5b = w5.as_bytes();
                        let mut p5 = p4;
                        buf[p5] = b' '; p5 += 1;
                        buf[p5..p5+w5b.len()].copy_from_slice(w5b); p5 += w5b.len();

                        for suf in suffixes {
                            let total_len = p5 + suf.len();
                            buf[p5..total_len].copy_from_slice(suf);

                            let state = sha256_single_block(&buf[..total_len]);
                            local_count += 1;
                            if check_hash(&state, target_prefix, &target_words) {
                                let text = std::str::from_utf8(&buf[..total_len]).unwrap_or("???");
                                println!("\nFOUND: '{}' after {:.1}s", text, start.elapsed().as_secs_f64());
                                found.store(true, Ordering::Relaxed);
                                return;
                            }

                            if let Some(cap) = w1_cap {
                                buf[0] = cap;
                                let state = sha256_single_block(&buf[..total_len]);
                                local_count += 1;
                                if check_hash(&state, target_prefix, &target_words) {
                                    let text = std::str::from_utf8(&buf[..total_len]).unwrap_or("???");
                                    println!("\nFOUND: '{}' after {:.1}s", text, start.elapsed().as_secs_f64());
                                    found.store(true, Ordering::Relaxed);
                                    return;
                                }
                                buf[0] = w1b[0];
                            } else {
                                local_count += 1;
                            }
                        }
                    }
                }
            }
        }

        let prev = counter.fetch_add(local_count, Ordering::Relaxed);
        let done = prev + local_count;
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            let rate = done as f64 / elapsed;
            eprintln!("  [{}/{}] start={:?}  {}M hashes  {:.1}M/s  {:.0}s elapsed",
                idx, starters.len(), w1, done / 1_000_000, rate / 1e6, elapsed);
        }
    });

    if !found.load(Ordering::Relaxed) {
        let elapsed = start.elapsed().as_secs_f64();
        let done = counter.load(Ordering::Relaxed);
        let rate = done as f64 / elapsed;
        println!("\nExhausted {} bigram-valid candidates in {:.1}s ({:.1}M/s), no match", done, elapsed, rate / 1e6);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() >= 2 && args[1] == "--bigram" {
        let bigram_file = args.get(2).map(|s| s.as_str()).unwrap_or("../tmp/bigrams.txt");
        let target_hex = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2";
        let target: Vec<u8> = hex::decode(target_hex).unwrap();
        bigram_search(bigram_file, &target);
    } else {
        let wordfile = args.get(1).map(|s| s.as_str()).unwrap_or("bench_words.txt");
        let content = fs::read_to_string(wordfile).expect("can't read word file");
        let words: Vec<String> = content.lines().filter(|l| !l.is_empty()).map(|s| s.to_string()).collect();
        let target_hex = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2";
        let target: Vec<u8> = hex::decode(target_hex).unwrap();
        brute_force(&words, &target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Sha256, Digest};

    #[test]
    fn test_single_block_matches_standard() {
        // Known test vectors
        let cases = [
            "hello",
            "You are wrong and dumb.",
            "it is not that easy",
            "a",
            "",
            "the quick brown fox jumps",
            "five very common english words!",
        ];
        for msg in &cases {
            let expected = Sha256::digest(msg.as_bytes());
            let state = sha256_single_block(msg.as_bytes());
            // Convert state to bytes for comparison
            let mut result = [0u8; 32];
            for (i, word) in state.iter().enumerate() {
                result[i*4..i*4+4].copy_from_slice(&word.to_be_bytes());
            }
            assert_eq!(&result[..], expected.as_slice(),
                "mismatch for {:?}", msg);
        }
    }

    #[test]
    fn test_target_hash_matches() {
        let target_hex = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2";
        let target: Vec<u8> = hex::decode(target_hex).unwrap();
        let target_words = target_to_words(&target);

        let state = sha256_single_block(b"You are wrong and dumb.");
        assert_eq!(state, target_words);
    }

    #[test]
    fn test_check_hash_rejects() {
        let target_hex = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2";
        let target: Vec<u8> = hex::decode(target_hex).unwrap();
        let target_words = target_to_words(&target);
        let target_prefix = target_words[0];

        // Wrong input
        let state = sha256_single_block(b"You are wrong and dumb?");
        assert!(!check_hash(&state, target_prefix, &target_words));

        // Right input
        let state = sha256_single_block(b"You are wrong and dumb.");
        assert!(check_hash(&state, target_prefix, &target_words));
    }

    #[test]
    fn test_prepare_words() {
        let words = vec!["hello".to_string(), "World".to_string()];
        let prepared = prepare_words(&words);
        assert_eq!(prepared[0].bare, b"hello");
        assert_eq!(prepared[0].spaced, b" hello");
        assert_eq!(prepared[0].capitalized_first, Some(b'H'));
        assert_eq!(prepared[1].bare, b"World");
        assert_eq!(prepared[1].spaced, b" World");
        assert_eq!(prepared[1].capitalized_first, None); // already uppercase
    }

    #[test]
    fn test_max_candidate_length() {
        // Verify our assumption: 5 words + 4 spaces + 1 punct < 55 bytes
        // Longest common words ~12 chars each: 5*12 + 4 + 1 = 65... too long!
        // But "very common" words are short: 3-6 chars typical
        // 5*8 + 4 + 1 = 45. Safe.
        // Let's check with actual bench words
        let content = fs::read_to_string("bench_words.txt").unwrap();
        let words: Vec<&str> = content.lines().filter(|l| !l.is_empty()).collect();
        let max_word_len = words.iter().map(|w| w.len()).max().unwrap();
        let max_candidate = max_word_len * 5 + 4 + 1; // 5 words + 4 spaces + 1 punct
        assert!(max_candidate <= 55,
            "max candidate {} bytes (max word {} chars) exceeds single-block limit",
            max_candidate, max_word_len);
    }
}
