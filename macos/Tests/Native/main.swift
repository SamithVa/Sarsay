// Drives a Composer with the built-in engine (NativeCandidateSource) and checks a few
// conversions end to end. Usage: build/native-test path/to/sarsay.bin
import Foundation

final class Sink: ComposerDelegate {
    var out = ""
    func composerCommit(_ text: String) { out += text }
    func composerDidChange(_ composer: Composer) {}
}

let args = CommandLine.arguments
guard args.count > 1, FileManager.default.fileExists(atPath: args[1]) else {
    print("usage: native-test MODEL (no model at \(args.count > 1 ? args[1] : "?"))")
    exit(2)
}
let src = NativeCandidateSource(modelPath: args[1])
var failures = 0

func waitIdle(_ c: Composer) {
    let end = Date().addingTimeInterval(10)
    while Date() < end {
        RunLoop.main.run(until: Date().addingTimeInterval(0.005))
        if c.status != .loading { return }
    }
}

func type(_ s: String, expect: String) {
    let sink = Sink()
    let c = Composer(source: src)
    c.delegate = sink
    let t0 = Date()
    for ch in s { c.handle(.char(ch)) }
    waitIdle(c)
    let ms = Date().timeIntervalSince(t0) * 1000
    if case .error(let msg) = c.status { print("ERROR: \(msg)"); exit(1) }
    let top = c.candidates.first?.text ?? ""
    c.handle(.space)
    waitIdle(c)
    let ok = sink.out == expect
    if !ok { failures += 1 }
    print("\(ok ? "ok  " : "FAIL") \(s) -> \(sink.out)  (top: \(top), \(String(format: "%.1f", ms)) ms incl. queueing)")
}

// first call waits for the model to load
let t0 = Date()
type("knhomtov", expect: "ខ្ញុំទៅ")
print(String(format: "model load + first word: %.0f ms", Date().timeIntervalSince(t0) * 1000))
type("knhomjongtovphsar", expect: "ខ្ញុំចង់ទៅផ្សារ")
type("otmeanwifite", expect: "អត់មានwifiទេ")
type("arkoun", expect: "អរគុណ")
type("sabay", expect: "សប្បាយ")

// prefix commit: pick the first prefix candidate, then commit the rest
let sink = Sink()
let c = Composer(source: src)
c.delegate = sink
for ch in "knhomtovsalarien" { c.handle(.char(ch)) }
waitIdle(c)
for (i, cand) in c.candidates.enumerated() { print("  \(i + 1). \(cand.text)  used=\(cand.used)") }
if let idx = c.candidates.firstIndex(where: { $0.used < c.buffer.unicodeScalars.count }) {
    c.handle(.char(Character(String(idx + 1))))
    waitIdle(c)
    print("picked #\(idx + 1): committed \"\(sink.out)\", buffer now \"\(c.buffer)\"")
}
c.handle(.space)
waitIdle(c)
print("final: \(sink.out)")
print(failures == 0 ? "all ok" : "\(failures) failed")
exit(failures == 0 ? 0 : 1)
