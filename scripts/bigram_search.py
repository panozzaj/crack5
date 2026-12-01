import hashlib, sys, time
from collections import defaultdict

TARGET = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2"

followers = defaultdict(list)
for line in open('bigrams.txt'):
    a, b, c = line.rstrip('\n').split('\t')
    followers[a].append(b)

vocab = sorted(followers.keys())
print(f"Words with at least one bigram follower: {len(vocab)}", flush=True)

suffixes = ["", ".", "!", "?"]
count = 0
found = None
t0 = time.time()

def search(chain, depth):
    global count, found
    if found: return
    if depth == 5:
        phrase = " ".join(chain)
        for suf in suffixes:
            for do_cap in [False, True]:
                cand = phrase + suf
                if do_cap:
                    cand = cand[0].upper() + cand[1:]
                count += 1
                if hashlib.sha256(cand.encode()).hexdigest() == TARGET:
                    found = repr(cand)
                    return
                # trailing newline
                count += 1
                if hashlib.sha256((cand + "\n").encode()).hexdigest() == TARGET:
                    found = repr(cand + "\\n")
                    return
        return
    last = chain[-1]
    for nw in followers.get(last, []):
        chain.append(nw)
        search(chain, depth + 1)
        chain.pop()
        if found: return

for i, start in enumerate(vocab):
    search([start], 1)
    if found:
        print(f"\nFOUND: {found} after {count:,} hashes, {time.time()-t0:.1f}s", flush=True)
        sys.exit(0)
    if i % 10 == 0:
        elapsed = time.time() - t0
        rate = count / elapsed if elapsed > 0 else 0
        print(f"  [{i}/{len(vocab)}] '{start}' | {count:,} hashes | {rate/1e6:.2f}M/s | {elapsed:.0f}s", flush=True)

print(f"\nExhausted {count:,} bigram-valid chains in {time.time()-t0:.1f}s, no match", flush=True)
