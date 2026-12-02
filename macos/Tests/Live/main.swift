// Asks the running engine for candidates through HTTPCandidateSource and drives a
// Composer with them. Needs the SSH tunnel: ssh -N -L 8765:localhost:8765 wanshan@10.103.11.97
import Foundation

final class Sink: ComposerDelegate {
    var out = ""
    func composerCommit(_ text: String) { out += text }
    func composerDidChange(_ composer: Composer) {}
}

let base = URL(string: ProcessInfo.processInfo.environment["SARSAY_URL"] ?? "http://localhost:8765")!
let src = HTTPCandidateSource(baseURL: base)
let sink = Sink()
let c = Composer(source: src)
c.delegate = sink

func waitIdle() {
    let end = Date().addingTimeInterval(5)
    while Date() < end {
        RunLoop.main.run(until: Date().addingTimeInterval(0.02))
        if c.status != .loading { return }
    }
}

let t0 = Date()
for ch in "knhomtovsalarien" { c.handle(.char(ch)) }
waitIdle()
let ms = Int(Date().timeIntervalSince(t0) * 1000)
if case .error(let msg) = c.status { print("ERROR: \(msg)"); exit(1) }
print("buffer: \(c.buffer)  (\(ms) ms for 16 keys)")
for (i, cand) in c.candidates.enumerated() { print("  \(i + 1). \(cand.text)  used=\(cand.used)") }

// Pick the first prefix candidate, then commit the rest with Space.
if let idx = c.candidates.firstIndex(where: { $0.used < c.buffer.unicodeScalars.count }) {
    c.handle(.char(Character(String(idx + 1))))
    print("picked #\(idx + 1): committed \"\(sink.out)\", buffer now \"\(c.buffer)\"")
    waitIdle()
}
c.handle(.space)
waitIdle()
print("final output: \(sink.out)")
exit(sink.out.isEmpty ? 1 : 0)
