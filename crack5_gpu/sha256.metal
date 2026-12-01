#include <metal_stdlib>
using namespace metal;

constant uint K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

constant uint NW [[function_constant(0)]];

inline uint rotr(uint x, uint n) {
    return (x >> n) | (x << (32 - n));
}

inline void sha256_compress(thread uint W[16], thread uint& a, thread uint& b,
                            thread uint& c, thread uint& d, thread uint& e,
                            thread uint& f, thread uint& g, thread uint& h) {
    for (int i = 0; i < 16; i++) {
        uint S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint T1 = h + S1 + (g ^ (e & (f ^ g))) + K[i] + W[i];
        uint S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint T2 = S0 + ((a & b) ^ (c & (a ^ b)));
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }
    for (int i = 16; i < 64; i++) {
        uint w15 = W[(i + 1) & 15];
        uint w2  = W[(i + 14) & 15];
        W[i & 15] = (rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10))
                   + W[(i + 9) & 15]
                   + (rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3))
                   + W[i & 15];
        uint S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint T1 = h + S1 + (g ^ (e & (f ^ g))) + K[i] + W[i & 15];
        uint S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint T2 = S0 + ((a & b) ^ (c & (a ^ b)));
        h = g; g = f; f = e; e = d + T1;
        d = c; c = b; b = a; a = T1 + T2;
    }
}

// Helper: pack bytes into W array at current position
inline void pack_byte(thread uint W[16], thread uint& wi, thread uint& shift, uchar b) {
    W[wi] |= ((uint)b) << shift;
    if (shift == 0) { wi++; shift = 24; } else shift -= 8;
}

// Each thread owns a 4-word prefix and loops word5 × 8 variants = 768 hashes.
kernel void sha256_crack(
    constant uchar*  word_data    [[buffer(0)]],
    constant uint*   word_info    [[buffer(1)]],
    constant uint*   target       [[buffer(2)]],
    device atomic_uint* result    [[buffer(3)]],
    constant ulong&  batch_offset [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(&result[0], memory_order_relaxed)) return;

    ulong prefix_id = (ulong)gid + batch_offset;
    ulong max_prefixes = (ulong)NW * NW * NW * NW;
    if (prefix_id >= max_prefixes) return;

    uint pidx[4];
    pidx[3] = (uint)(prefix_id % NW); prefix_id /= NW;
    pidx[2] = (uint)(prefix_id % NW); prefix_id /= NW;
    pidx[1] = (uint)(prefix_id % NW); prefix_id /= NW;
    pidx[0] = (uint)(prefix_id);

    // Build prefix "word0 word1 word2 word3 " (including trailing space)
    uint W_pfx[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    uint pfx_wi = 0, pfx_shift = 24;
    uchar first_byte = 0;

    for (int w = 0; w < 4; w++) {
        if (w > 0) pack_byte(W_pfx, pfx_wi, pfx_shift, ' ');
        uint info = word_info[pidx[w]];
        uint wo = info >> 16;
        uint wl = info & 0xFFFF;
        for (uint j = 0; j < wl; j++) {
            uchar b = word_data[wo + j];
            if (w == 0 && j == 0) first_byte = b;
            pack_byte(W_pfx, pfx_wi, pfx_shift, b);
        }
    }
    pack_byte(W_pfx, pfx_wi, pfx_shift, ' ');
    uint pfx_len = 0;
    for (int w = 0; w < 4; w++) pfx_len += (word_info[pidx[w]] & 0xFFFF) + 1;

    uchar first_upper = (first_byte >= 'a' && first_byte <= 'z') ? first_byte - 32 : first_byte;
    bool has_cap = (first_byte != first_upper);
    uint w0_lower = W_pfx[0];
    uint w0_upper = has_cap ? (W_pfx[0] ^ (0x20u << 24)) : W_pfx[0];

    uint target0 = target[0];

    // Loop over all word5 values
    for (uint w5 = 0; w5 < NW; w5++) {
        if (atomic_load_explicit(&result[0], memory_order_relaxed)) return;

        uint info5 = word_info[w5];
        uint wo5 = info5 >> 16;
        uint wl5 = info5 & 0xFFFF;

        // Build full W: prefix + word5
        uint W_full[16];
        for (int i = 0; i < 16; i++) W_full[i] = W_pfx[i];
        uint wi = pfx_wi, shift = pfx_shift;
        for (uint j = 0; j < wl5; j++) {
            W_full[wi] |= ((uint)word_data[wo5 + j]) << shift;
            if (shift == 0) { wi++; shift = 24; } else shift -= 8;
        }

        uint base_len = pfx_len + wl5;
        uint suf_wi = base_len / 4;
        uint suf_shift = (3 - (base_len % 4)) * 8;
        uint pad_wi_suf = (base_len + 1) / 4;
        uint pad_shift_suf = (3 - ((base_len + 1) % 4)) * 8;

        for (int cap = 0; cap < 2; cap++) {
            if (cap == 1 && !has_cap) continue;

            for (int s = 0; s < 4; s++) {
                uint W[16];
                for (int i = 0; i < 16; i++) W[i] = W_full[i];

                W[0] = (cap == 0) ? w0_lower : w0_upper;

                if (s > 0) {
                    uchar suf_char = (s == 1) ? '.' : (s == 2) ? '!' : '?';
                    W[suf_wi] |= ((uint)suf_char) << suf_shift;
                    W[pad_wi_suf] |= 0x80u << pad_shift_suf;
                    W[15] = (base_len + 1) * 8;
                } else {
                    W[suf_wi] |= 0x80u << suf_shift;
                    W[15] = base_len * 8;
                }

                uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
                uint e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;

                sha256_compress(W, a, b, c, d, e, f, g, h);

                a += 0x6a09e667;
                if (a != target0) continue;
                b += 0xbb67ae85;
                if (b != target[1]) continue;
                c += 0x3c6ef372; d += 0xa54ff53a;
                e += 0x510e527f; f += 0x9b05688c;
                g += 0x1f83d9ab; h += 0x5be0cd19;

                if (c != target[2] || d != target[3] || e != target[4] ||
                    f != target[5] || g != target[6] || h != target[7]) continue;

                uint variant = cap * 4 + s;
                uint exp = 0;
                if (atomic_compare_exchange_weak_explicit(&result[0], &exp, 1,
                        memory_order_relaxed, memory_order_relaxed)) {
                    atomic_store_explicit(&result[1], pidx[0], memory_order_relaxed);
                    atomic_store_explicit(&result[2], pidx[1], memory_order_relaxed);
                    atomic_store_explicit(&result[3], pidx[2], memory_order_relaxed);
                    atomic_store_explicit(&result[4], pidx[3], memory_order_relaxed);
                    atomic_store_explicit(&result[5], w5, memory_order_relaxed);
                    atomic_store_explicit(&result[6], variant, memory_order_relaxed);
                }
                return;
            }
        }
    }
}

// Bigram-guided search: each thread owns a (w1,w2,w3,w4) 4-tuple from the
// CPU-flattened bigram graph and loops w5 over followers(w4).
// Single-level inner loop avoids the GPU hang from deeply nested variable loops.
kernel void sha256_crack_bigram(
    constant uchar*   word_data       [[buffer(0)]],
    constant uint*    word_info       [[buffer(1)]],
    constant uint*    target          [[buffer(2)]],
    device atomic_uint* result        [[buffer(3)]],
    constant ulong&   batch_offset    [[buffer(4)]],
    constant ushort*  tuple_buf       [[buffer(5)]],  // packed (w1,w2,w3,w4) × N
    constant uint*    follower_start  [[buffer(6)]],
    constant ushort*  follower_data   [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(&result[0], memory_order_relaxed)) return;

    ulong idx = (ulong)gid + batch_offset;

    uint w1 = tuple_buf[idx * 4];
    uint w2 = tuple_buf[idx * 4 + 1];
    uint w3 = tuple_buf[idx * 4 + 2];
    uint w4 = tuple_buf[idx * 4 + 3];

    // Build prefix "w1 w2 w3 w4 " into W_prefix
    uint W_prefix[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    uint pfx_wi = 0, pfx_shift = 24;
    uchar first_byte = 0;
    uint pfx_bytes = 0;

    uint word_indices[4] = {w1, w2, w3, w4};
    for (int w = 0; w < 4; w++) {
        if (w > 0) { pack_byte(W_prefix, pfx_wi, pfx_shift, ' '); pfx_bytes++; }
        uint info = word_info[word_indices[w]];
        uint wo = info >> 16, wl = info & 0xFFFF;
        for (uint j = 0; j < wl; j++) {
            uchar b = word_data[wo + j];
            if (pfx_bytes == 0) first_byte = b;
            pack_byte(W_prefix, pfx_wi, pfx_shift, b);
            pfx_bytes++;
        }
    }
    pack_byte(W_prefix, pfx_wi, pfx_shift, ' ');
    pfx_bytes++;

    uchar first_upper = (first_byte >= 'a' && first_byte <= 'z') ? first_byte - 32 : first_byte;
    bool has_cap = (first_byte != first_upper);
    uint w0_lower = W_prefix[0];
    uint w0_upper = has_cap ? (W_prefix[0] ^ (0x20u << 24)) : W_prefix[0];
    uint target0 = target[0];

    // Loop w5 over followers(w4) — single shallow loop
    uint f5_start = follower_start[w4];
    uint f5_end   = follower_start[w4 + 1];

    for (uint fi5 = f5_start; fi5 < f5_end; fi5++) {
        uint w5 = follower_data[fi5];
        uint info5 = word_info[w5];
        uint wo5 = info5 >> 16, wl5 = info5 & 0xFFFF;
        uint base_len = pfx_bytes + wl5;

        for (int cap = 0; cap < 2; cap++) {
            if (cap == 1 && !has_cap) continue;

            for (int s = 0; s < 4; s++) {
                uint W[16];
                for (int i = 0; i < 16; i++) W[i] = W_prefix[i];
                W[0] = (cap == 0) ? w0_lower : w0_upper;

                uint wi = pfx_wi, shift = pfx_shift;
                for (uint j = 0; j < wl5; j++) {
                    W[wi] |= ((uint)word_data[wo5 + j]) << shift;
                    if (shift == 0) { wi++; shift = 24; } else shift -= 8;
                }

                uint msg_len = base_len;
                if (s > 0) {
                    uchar suf_char = (s == 1) ? '.' : (s == 2) ? '!' : '?';
                    W[wi] |= ((uint)suf_char) << shift;
                    if (shift == 0) { wi++; shift = 24; } else shift -= 8;
                    msg_len++;
                }

                W[wi] |= 0x80u << shift;
                W[15] = msg_len * 8;

                uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
                uint e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;
                sha256_compress(W, a, b, c, d, e, f, g, h);

                a += 0x6a09e667;
                if (a != target0) continue;
                b += 0xbb67ae85;
                if (b != target[1]) continue;
                c += 0x3c6ef372; d += 0xa54ff53a;
                e += 0x510e527f; f += 0x9b05688c;
                g += 0x1f83d9ab; h += 0x5be0cd19;

                if (c != target[2] || d != target[3] || e != target[4] ||
                    f != target[5] || g != target[6] || h != target[7]) continue;

                uint variant = cap * 4 + s;
                uint exp = 0;
                if (atomic_compare_exchange_weak_explicit(&result[0], &exp, 1,
                        memory_order_relaxed, memory_order_relaxed)) {
                    atomic_store_explicit(&result[1], w1, memory_order_relaxed);
                    atomic_store_explicit(&result[2], w2, memory_order_relaxed);
                    atomic_store_explicit(&result[3], w3, memory_order_relaxed);
                    atomic_store_explicit(&result[4], w4, memory_order_relaxed);
                    atomic_store_explicit(&result[5], w5, memory_order_relaxed);
                    atomic_store_explicit(&result[6], variant, memory_order_relaxed);
                }
                return;
            }
        }
    }
}

// Debug kernel for verification
kernel void sha256_debug(
    constant uchar*  message      [[buffer(0)]],
    constant uint&   message_len  [[buffer(1)]],
    device uint*     hash_out     [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0) return;

    uchar msg[64];
    for (int i = 0; i < 64; i++) msg[i] = 0;
    uint mlen = message_len;
    for (uint i = 0; i < mlen; i++) msg[i] = message[i];

    msg[mlen] = 0x80;
    ulong bit_len = (ulong)mlen * 8;
    msg[62] = (uchar)(bit_len >> 8);
    msg[63] = (uchar)(bit_len);

    uint W[16];
    for (int i = 0; i < 16; i++) {
        W[i] = ((uint)msg[i*4] << 24) | ((uint)msg[i*4+1] << 16) |
                ((uint)msg[i*4+2] << 8) |  (uint)msg[i*4+3];
    }

    uint a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
    uint e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;

    sha256_compress(W, a, b, c, d, e, f, g, h);

    hash_out[0] = a + 0x6a09e667;
    hash_out[1] = b + 0xbb67ae85;
    hash_out[2] = c + 0x3c6ef372;
    hash_out[3] = d + 0xa54ff53a;
    hash_out[4] = e + 0x510e527f;
    hash_out[5] = f + 0x9b05688c;
    hash_out[6] = g + 0x1f83d9ab;
    hash_out[7] = h + 0x5be0cd19;
}
