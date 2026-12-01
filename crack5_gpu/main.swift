import Foundation
import Metal

setbuf(stdout, nil)  // disable buffering so output appears immediately in pipes

let TARGET_HEX = "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2"

func hexToUInt32BE(_ hex: String) -> [UInt32] {
    var result = [UInt32]()
    var i = hex.startIndex
    while i < hex.endIndex {
        let j = hex.index(i, offsetBy: 8)
        result.append(UInt32(hex[i..<j], radix: 16)!)
        i = j
    }
    return result
}

// --- Parse args ---
var testMode = false
var debugMode = false
var bigramMode = false
var wordFile = "../crack5/bench_words.txt"
var bigramFile = "../tmp/bigrams.txt"
for arg in CommandLine.arguments.dropFirst() {
    if arg == "--test" { testMode = true }
    else if arg == "--debug" { debugMode = true }
    else if arg == "--bigram" { bigramMode = true; wordFile = "../tmp/vocab_extended.txt" }
    else { wordFile = arg }
}

// --- Load words ---
let words: [String]
if testMode {
    words = ["you", "are", "wrong", "and", "dumb"]
    print("TEST MODE: 5 words, target = 'You are wrong and dumb.'")
} else {
    let content = try! String(contentsOfFile: wordFile, encoding: .utf8)
    words = content.split(separator: "\n").filter { !$0.isEmpty }.map(String.init)
}
let N = UInt64(words.count)

// --- Pack word data for GPU ---
var wordData = [UInt8]()
var wordInfo = [UInt32]()
for word in words {
    let offset = UInt32(wordData.count)
    let bytes = Array(word.utf8)
    wordData.append(contentsOf: bytes)
    wordInfo.append((offset << 16) | UInt32(bytes.count))
}

// --- Metal setup ---
guard let device = MTLCreateSystemDefaultDevice() else {
    fatalError("No Metal device found")
}

let execURL = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
let shaderPath = execURL.appendingPathComponent("sha256.metal").path
let shaderSource = try! String(contentsOfFile: shaderPath, encoding: .utf8)

let library: MTLLibrary
do {
    library = try device.makeLibrary(source: shaderSource, options: nil)
} catch {
    fatalError("Metal shader compile error: \(error)")
}

// Set vocabulary size as function constant (avoids expensive runtime division)
let constantValues = MTLFunctionConstantValues()
var numWordsConst = UInt32(words.count)
constantValues.setConstantValue(&numWordsConst, type: .uint, index: 0)

guard let function = try? library.makeFunction(name: "sha256_crack", constantValues: constantValues) else {
    fatalError("Kernel function 'sha256_crack' not found")
}

let pipeline: MTLComputePipelineState
do {
    pipeline = try device.makeComputePipelineState(function: function)
} catch {
    fatalError("Pipeline error: \(error)")
}

guard let queue = device.makeCommandQueue() else {
    fatalError("Cannot create command queue")
}

print("GPU: \(device.name)")
print("Max threadgroup size: \(pipeline.maxTotalThreadsPerThreadgroup)")
print("Thread execution width: \(pipeline.threadExecutionWidth)")

// --- Debug mode: verify SHA-256 against known test vectors ---
if debugMode {
    guard let debugFn = library.makeFunction(name: "sha256_debug") else {
        fatalError("sha256_debug kernel not found")
    }
    let debugPipeline = try! device.makeComputePipelineState(function: debugFn)

    struct TestVector { let msg: String; let expected: String }
    let vectors: [TestVector] = [
        TestVector(msg: "", expected: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        TestVector(msg: "abc", expected: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        TestVector(msg: "hello", expected: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
        TestVector(msg: "You are wrong and dumb.", expected: "baa30e7fba2268d9eb92ffedad0dabb81ee40d402c23239ee3fdb6f09651eeb2"),
    ]

    var allPass = true
    for tv in vectors {
        let msgBytes = Array(tv.msg.utf8)
        let msgBuf = device.makeBuffer(bytes: msgBytes.isEmpty ? [UInt8(0)] : msgBytes,
                                       length: max(msgBytes.count, 1), options: .storageModeShared)!
        var msgLen = UInt32(msgBytes.count)
        let hashBuf = device.makeBuffer(length: 24 * 4, options: .storageModeShared)!

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(debugPipeline)
        enc.setBuffer(msgBuf, offset: 0, index: 0)
        enc.setBytes(&msgLen, length: 4, index: 1)
        enc.setBuffer(hashBuf, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let hp = hashBuf.contents().bindMemory(to: UInt32.self, capacity: 24)
        let got = (0..<8).map { String(format: "%08x", hp[$0]) }.joined()
        let pass = got == tv.expected
        print("  SHA256(\"\(tv.msg)\") = \(got) \(pass ? "PASS" : "FAIL")")
        if !pass {
            print("    expected: \(tv.expected)")
            print("    W[0..3]: \((0..<4).map { String(format: "%08x", hp[$0 + 8]) }.joined(separator: " "))")
            print("    K[0]: \(String(format: "%08x", hp[12]))  msg_len: \(hp[13])")
            print("    Round 0: S1=\(String(format: "%08x", hp[16])) ch=\(String(format: "%08x", hp[17])) T1=\(String(format: "%08x", hp[18]))")
            print("    Round 0: S0=\(String(format: "%08x", hp[19])) maj=\(String(format: "%08x", hp[20])) T2=\(String(format: "%08x", hp[21]))")
            print("    Round 0: a=\(String(format: "%08x", hp[22])) e=\(String(format: "%08x", hp[23]))")
            allPass = false
        }
    }
    print(allPass ? "All tests passed!" : "SOME TESTS FAILED")
    exit(allPass ? 0 : 1)
}

// --- Create shared buffers (used by all modes) ---
let wordDataBuf = device.makeBuffer(
    bytes: wordData.isEmpty ? [UInt8(0)] : wordData,
    length: max(wordData.count, 1),
    options: .storageModeShared)!

let wordInfoBuf = device.makeBuffer(
    bytes: wordInfo,
    length: wordInfo.count * MemoryLayout<UInt32>.stride,
    options: .storageModeShared)!

var target = hexToUInt32BE(TARGET_HEX)
let targetBuf = device.makeBuffer(
    bytes: &target,
    length: 8 * MemoryLayout<UInt32>.stride,
    options: .storageModeShared)!

// --- Bigram mode ---
if bigramMode {
    let bigramContent = try! String(contentsOfFile: bigramFile, encoding: .utf8)
    let wordToIdx = Dictionary(uniqueKeysWithValues: words.enumerated().map { ($1, $0) })

    // Build follower graph (CSR format)
    var followers: [[Int]] = Array(repeating: [], count: words.count)
    for line in bigramContent.split(separator: "\n") {
        let parts = line.split(separator: "\t")
        if parts.count >= 2, let i = wordToIdx[String(parts[0])], let j = wordToIdx[String(parts[1])] {
            followers[i].append(j)
        }
    }

    // CSR: follower_start[i..i+1] indexes into follower_flat
    var followerStart = [UInt32]()
    var followerFlat = [UInt16]()
    for i in 0..<words.count {
        followerStart.append(UInt32(followerFlat.count))
        for j in followers[i] { followerFlat.append(UInt16(j)) }
    }
    followerStart.append(UInt32(followerFlat.count))

    // Enumerate all valid (w1, w2, w3) trigrams
    var trigrams = [UInt16]()
    for w1 in 0..<words.count where !followers[w1].isEmpty {
        for w2 in followers[w1] where !followers[w2].isEmpty {
            for w3 in followers[w2] where !followers[w3].isEmpty {
                trigrams.append(UInt16(w1))
                trigrams.append(UInt16(w2))
                trigrams.append(UInt16(w3))
            }
        }
    }
    let numTrigrams = trigrams.count / 3

    // Flatten trigrams into 4-tuples: for each (w1,w2,w3), expand w4 from followers(w3)
    // This moves the w4 loop to CPU so the GPU only has a single-level w5 loop
    var tuples = [UInt16]()  // packed (w1,w2,w3,w4) × N
    var totalHashes: UInt64 = 0
    for i in stride(from: 0, to: trigrams.count, by: 3) {
        let w1 = trigrams[i], w2 = trigrams[i+1], w3 = Int(trigrams[i+2])
        for w4 in followers[w3] {
            tuples.append(w1)
            tuples.append(w2)
            tuples.append(trigrams[i+2])
            tuples.append(UInt16(w4))
            totalHashes += UInt64(followers[w4].count) * 8
        }
    }
    let numTuples = tuples.count / 4

    print("Bigram mode: \(words.count) words, \(followerFlat.count) bigram pairs")
    print("4-tuples: \(numTuples), total hashes: \(totalHashes)")
    print("Tuple buffer: \(tuples.count * 2 / 1_000_000) MB")

    // Create bigram kernel pipeline
    guard let bigramFn = library.makeFunction(name: "sha256_crack_bigram") else {
        fatalError("sha256_crack_bigram kernel not found")
    }
    let bigramPipeline = try! device.makeComputePipelineState(function: bigramFn)
    let bigramTgSize = min(bigramPipeline.maxTotalThreadsPerThreadgroup, 256)

    // GPU buffers
    let tupleBuf = device.makeBuffer(bytes: tuples, length: tuples.count * 2, options: .storageModeShared)!
    let fStartBuf = device.makeBuffer(bytes: followerStart, length: followerStart.count * 4, options: .storageModeShared)!
    let fDataBuf = device.makeBuffer(bytes: followerFlat, length: max(followerFlat.count * 2, 1), options: .storageModeShared)!

    let resultBuf = device.makeBuffer(length: 8 * 4, options: .storageModeShared)!
    memset(resultBuf.contents(), 0, 8 * 4)

    let batchSize = min(numTuples, 4 * 1024 * 1024)
    let numBatches = (numTuples + batchSize - 1) / batchSize
    let avgWork = numTuples > 0 ? totalHashes / UInt64(numTuples) : 0

    print("Batch size: \(batchSize / 1024)K tuples, batches: \(numBatches)")
    print("")

    let start = CFAbsoluteTimeGetCurrent()
    var found = false

    for batch in 0..<numBatches {
        var batchOffset = UInt64(batch * batchSize)
        let threads = min(batchSize, numTuples - batch * batchSize)

        guard let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else { continue }

        enc.setComputePipelineState(bigramPipeline)
        enc.setBuffer(wordDataBuf, offset: 0, index: 0)
        enc.setBuffer(wordInfoBuf, offset: 0, index: 1)
        enc.setBuffer(targetBuf, offset: 0, index: 2)
        enc.setBuffer(resultBuf, offset: 0, index: 3)
        enc.setBytes(&batchOffset, length: 8, index: 4)
        enc.setBuffer(tupleBuf, offset: 0, index: 5)
        enc.setBuffer(fStartBuf, offset: 0, index: 6)
        enc.setBuffer(fDataBuf, offset: 0, index: 7)

        enc.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: bigramTgSize, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        if let error = cmdBuf.error {
            print("GPU error batch \(batch): \(error)")
            break
        }

        let rp = resultBuf.contents().bindMemory(to: UInt32.self, capacity: 8)
        if rp[0] != 0 {
            let indices = (1...5).map { Int(rp[$0]) }
            let variant = Int(rp[6])
            var phrase = indices.map { words[$0] }.joined(separator: " ")
            if variant >= 4 {
                let first = phrase.removeFirst()
                phrase = String(first).uppercased() + phrase
            }
            let suffixes = ["", ".", "!", "?"]
            phrase += suffixes[variant % 4]

            let elapsed = CFAbsoluteTimeGetCurrent() - start
            let hashesEst = (Double(batchOffset) + Double(threads)) * Double(avgWork)
            print(String(format: "\nFOUND: '%@' after %.1fs (~%.0fM/s)",
                         phrase, elapsed, hashesEst / elapsed / 1e6))
            found = true
            break
        }

        if batch % 10 == 0 || batch == numBatches - 1 {
            let elapsed = CFAbsoluteTimeGetCurrent() - start
            let tuplesDone = Double(min((batch + 1) * batchSize, numTuples))
            let pct = tuplesDone / Double(numTuples) * 100
            let hashesEst = tuplesDone * Double(avgWork)
            let rate = hashesEst / elapsed
            let eta = (Double(totalHashes) - hashesEst) / max(rate, 1)
            print(String(format: "  Batch %d/%d (%.1f%%)  ~%.0fM/s  %.0fs elapsed  ETA ~%.0fs",
                         batch, numBatches, min(pct, 100), rate / 1e6, elapsed, eta))
        }
    }

    if !found {
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let rate = Double(totalHashes) / elapsed
        print(String(format: "\nExhausted %llu hashes in %.1fs (%.1fM/s), no match",
                     totalHashes, elapsed, rate / 1e6))
    }
    exit(found ? 0 : 1)
}

// --- Brute-force mode buffers ---
let resultBuf = device.makeBuffer(
    length: 8 * MemoryLayout<UInt32>.stride,
    options: .storageModeShared)!
memset(resultBuf.contents(), 0, 8 * MemoryLayout<UInt32>.stride)

// --- Dispatch ---
// Each thread owns a 4-word prefix and loops word5 × 8 variants internally
let totalPrefixes: UInt64 = N * N * N * N
let totalHashes: UInt64 = totalPrefixes * N * 8
let batchSize: UInt64 = min(totalPrefixes, 16 * 1024 * 1024)  // up to 16M prefix threads per batch
let numBatches: UInt64 = (totalPrefixes + batchSize - 1) / batchSize
let tgSize = min(pipeline.maxTotalThreadsPerThreadgroup, 256)

print("Words: \(words.count), prefixes: \(totalPrefixes), total hashes: \(totalHashes)")
print("Batch size: \(batchSize / 1_000_000)M prefixes, batches: \(numBatches)")
print("")

let start = CFAbsoluteTimeGetCurrent()
var found = false

for batch: UInt64 in 0..<numBatches {
    var batchOffset: UInt64 = batch * batchSize
    let threads = Int(min(batchSize, totalPrefixes - batchOffset))

    guard let cmdBuf = queue.makeCommandBuffer(),
          let enc = cmdBuf.makeComputeCommandEncoder() else { continue }

    enc.setComputePipelineState(pipeline)
    enc.setBuffer(wordDataBuf, offset: 0, index: 0)
    enc.setBuffer(wordInfoBuf, offset: 0, index: 1)
    enc.setBuffer(targetBuf, offset: 0, index: 2)
    enc.setBuffer(resultBuf, offset: 0, index: 3)
    enc.setBytes(&batchOffset, length: 8, index: 4)

    enc.dispatchThreads(
        MTLSize(width: threads, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: tgSize, height: 1, depth: 1)
    )
    enc.endEncoding()
    cmdBuf.commit()
    cmdBuf.waitUntilCompleted()

    if let error = cmdBuf.error {
        print("GPU error on batch \(batch): \(error)")
        break
    }

    // Check result
    let rp = resultBuf.contents().bindMemory(to: UInt32.self, capacity: 8)
    if rp[0] != 0 {
        let indices = (1...5).map { Int(rp[$0]) }
        let variant = Int(rp[6])
        var phrase = indices.map { words[$0] }.joined(separator: " ")
        if variant >= 4 {
            let first = phrase.removeFirst()
            phrase = String(first).uppercased() + phrase
        }
        let suffixes = ["", ".", "!", "?"]
        phrase += suffixes[variant % 4]

        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let hashesDone = (Double(batchOffset) + Double(threads)) * Double(N) * 8
        print(String(format: "FOUND: '%@' after %.3fs (%.1fM/s)",
                     phrase, elapsed, hashesDone / elapsed / 1e6))
        found = true
        break
    }

    // Progress (report in hashes, not combos, for comparison with CPU)
    if batch % 20 == 0 || batch == numBatches - 1 {
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let prefixDone = Double(batchOffset + UInt64(threads))
        let hashesDone = prefixDone * Double(N) * 8
        let rate = hashesDone / elapsed
        let remaining = Double(totalHashes) - hashesDone
        let eta = remaining / rate
        let pct = hashesDone / Double(totalHashes) * 100
        print(String(format: "  Batch %llu/%llu (%.1f%%)  %.1fM/s  ETA %.0fs",
                     batch, numBatches, pct, rate / 1e6, eta))
    }
}

if !found {
    let elapsed = CFAbsoluteTimeGetCurrent() - start
    let rate = Double(totalHashes) / elapsed
    print(String(format: "\nExhausted %llu candidates in %.1fs (%.1fM/s), no match",
                 totalHashes, elapsed, rate / 1e6))
}
