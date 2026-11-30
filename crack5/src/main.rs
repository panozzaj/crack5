use sha2::{Sha256, Digest};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

fn check(buf: &[u8], target: &[u8]) -> bool {
    let hash = Sha256::digest(buf);
    hash.as_slice() == target
}

fn brute_force(words: &[String], target: &[u8]) {
    let n = words.len();
    let suffixes = ["", ".", "!", "?"];
    let total: u64 = (n as u64).pow(5) * (suffixes.len() as u64) * 2;
    println!("Brute force: {} words, {} total candidates", n, total);
    println!("Using {} threads", rayon::current_num_threads());

    let start = Instant::now();
    let found = AtomicBool::new(false);
    let counter = AtomicU64::new(0);

    (0..n).into_par_iter().for_each(|a| {
        if found.load(Ordering::Relaxed) { return; }
        let mut buf = String::with_capacity(256);
        let mut local_count: u64 = 0;

        for b in 0..n {
            for c in 0..n {
                if found.load(Ordering::Relaxed) { return; }
                for d in 0..n {
                    for e in 0..n {
                        for suf in &suffixes {
                            buf.clear();
                            buf.push_str(&words[a]);
                            buf.push(' ');
                            buf.push_str(&words[b]);
                            buf.push(' ');
                            buf.push_str(&words[c]);
                            buf.push(' ');
                            buf.push_str(&words[d]);
                            buf.push(' ');
                            buf.push_str(&words[e]);
                            buf.push_str(suf);

                            local_count += 1;
                            if check(buf.as_bytes(), target) {
                                println!("\nFOUND: '{}' after {:.1}s", buf, start.elapsed().as_secs_f64());
                                found.store(true, Ordering::Relaxed);
                                return;
                            }

                            // Capitalized first word
                            let first_byte = buf.as_bytes()[0];
                            if first_byte.is_ascii_lowercase() {
                                unsafe { buf.as_bytes_mut()[0] = first_byte.to_ascii_uppercase(); }
                                local_count += 1;
                                if check(buf.as_bytes(), target) {
                                    println!("\nFOUND: '{}' after {:.1}s", buf, start.elapsed().as_secs_f64());
                                    found.store(true, Ordering::Relaxed);
                                    return;
                                }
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
        let rate = done as f64 / elapsed;
        let eta = (total - done) as f64 / rate;
        eprintln!("  word[{}]={:?} done  {}M / {}M ({:.1}%)  {:.1}M/s  ETA {:.0}s",
            a, words[a], done / 1_000_000, total / 1_000_000,
            100.0 * done as f64 / total as f64, rate / 1e6, eta);
    });

    if !found.load(Ordering::Relaxed) {
        let elapsed = start.elapsed().as_secs_f64();
        let done = counter.load(Ordering::Relaxed);
        println!("\nExhausted {} candidates in {:.1}s, no match", done, elapsed);
    }
}

fn bigram_search(bigram_file: &str, target: &[u8]) {
    // Load bigrams: word -> list of followers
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

    let suffixes = ["", ".", "!", "?"];
    println!("Bigram search: {} starting words, avg {:.1} followers",
        starters.len(),
        followers.values().map(|v| v.len()).sum::<usize>() as f64 / followers.len() as f64);
    println!("Using {} threads", rayon::current_num_threads());

    let start = Instant::now();
    let found = AtomicBool::new(false);
    let counter = AtomicU64::new(0);

    starters.par_iter().enumerate().for_each(|(idx, w1)| {
        if found.load(Ordering::Relaxed) { return; }
        let mut buf = String::with_capacity(256);
        let mut local_count: u64 = 0;

        let empty = vec![];
        let f1 = followers.get(w1).unwrap_or(&empty);
        for w2 in f1 {
            if found.load(Ordering::Relaxed) { return; }
            let f2 = followers.get(w2).unwrap_or(&empty);
            for w3 in f2 {
                if found.load(Ordering::Relaxed) { return; }
                let f3 = followers.get(w3).unwrap_or(&empty);
                for w4 in f3 {
                    if found.load(Ordering::Relaxed) { return; }
                    let f4 = followers.get(w4).unwrap_or(&empty);
                    for w5 in f4 {
                        for suf in &suffixes {
                            buf.clear();
                            buf.push_str(w1);
                            buf.push(' ');
                            buf.push_str(w2);
                            buf.push(' ');
                            buf.push_str(w3);
                            buf.push(' ');
                            buf.push_str(w4);
                            buf.push(' ');
                            buf.push_str(w5);
                            buf.push_str(suf);

                            local_count += 1;
                            if check(buf.as_bytes(), target) {
                                println!("\nFOUND: '{}' after {:.1}s", buf, start.elapsed().as_secs_f64());
                                found.store(true, Ordering::Relaxed);
                                return;
                            }

                            // Capitalized first word
                            let first_byte = buf.as_bytes()[0];
                            if first_byte.is_ascii_lowercase() {
                                unsafe { buf.as_bytes_mut()[0] = first_byte.to_ascii_uppercase(); }
                                local_count += 1;
                                if check(buf.as_bytes(), target) {
                                    println!("\nFOUND: '{}' after {:.1}s", buf, start.elapsed().as_secs_f64());
                                    found.store(true, Ordering::Relaxed);
                                    return;
                                }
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
        println!("\nExhausted {} bigram-valid candidates in {:.1}s, no match", done, elapsed);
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
        let wordfile = args.get(1).map(|s| s.as_str()).unwrap_or("../tmp/top50.txt");
        let content = fs::read_to_string(wordfile).expect("can't read word file");
        let words: Vec<String> = content.lines().filter(|l| !l.is_empty()).map(|s| s.to_string()).collect();
        let target_hex = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2";
        let target: Vec<u8> = hex::decode(target_hex).unwrap();
        brute_force(&words, &target);
    }
}
