// Unit tests for the Composer state machine with a scripted candidate source.
// Run with `make test`.
import Foundation

final class MockSource: CandidateSource {
    var table: [String: [Candidate]] = [:]
    var failing = false
    var pending: [(String, (Result<[Candidate], CandidateError>) -> Void)] = []
    var contexts: [String] = []

    func candidates(for buffer: String, context: String,
                    completion: @escaping (Result<[Candidate], CandidateError>) -> Void) {
        contexts.append(context)
        pending.append((buffer, completion))
    }
    /// Answer every outstanding request, oldest first.
    func flush() {
        while !pending.isEmpty {
            let (buf, done) = pending.removeFirst()
            if failing { done(.failure(.unreachable("down"))) }
            else { done(.success(table[buf] ?? [Candidate(text: "<\(buf)>", used: buf.unicodeScalars.count)])) }
        }
    }
}

final class Sink: ComposerDelegate {
    var out = ""
    func composerCommit(_ text: String) { out += text }
    func composerDidChange(_ composer: Composer) {}
}

var failures = 0
func check(_ cond: Bool, _ what: String, line: Int = #line) {
    if cond { print("  ok   \(what)") } else { print("  FAIL \(what) (line \(line))"); failures += 1 }
}
func make() -> (Composer, MockSource, Sink) {
    let src = MockSource(), sink = Sink(), c = Composer(source: src)
    c.delegate = sink
    return (c, src, sink)
}
func type(_ c: Composer, _ s: String) { for ch in s { c.handle(.char(ch)) } }

print("keys with an empty buffer go to the app")
do {
    let (c, _, _) = make()
    check(!c.handle(.space), "space passes through")
    check(!c.handle(.enter), "enter passes through")
    check(!c.handle(.backspace), "backspace passes through")
    check(c.handle(.char("k")), "a letter starts composing")
}

print("space commits #1 once candidates arrive")
do {
    let (c, src, sink) = make()
    src.table["knhom"] = [Candidate(text: "ខ្ញុំ", used: 5), Candidate(text: "ខ្ញ", used: 4)]
    type(c, "knhom"); src.flush()
    c.handle(.space)
    check(sink.out == "ខ្ញុំ", "committed ខ្ញុំ")
    check(c.buffer.isEmpty && !c.isComposing, "buffer empty")
}

print("picking a prefix keeps the rest of the buffer")
do {
    let (c, src, sink) = make()
    src.table["knhomtov"] = [Candidate(text: "ខ្ញុំទៅ", used: 8), Candidate(text: "ខ្ញុំ", used: 5)]
    src.table["tov"] = [Candidate(text: "ទៅ", used: 3)]
    type(c, "knhomtov"); src.flush()
    c.handle(.char("2"))
    check(sink.out == "ខ្ញុំ", "committed prefix")
    check(c.buffer == "tov", "rest is 'tov'")
    src.flush()
    check(src.contexts.last == "ខ្ញុំ", "committed text is sent as context")
    c.handle(.enter)
    check(sink.out == "ខ្ញុំទៅ", "enter commits the rest")
}

print("a pick typed before candidates arrive waits, and later keys stay in order")
do {
    let (c, src, sink) = make()
    src.table["ab"] = [Candidate(text: "A", used: 1), Candidate(text: "AB", used: 2)]
    type(c, "ab")
    c.handle(.char("2"))          // candidates for "ab" not here yet
    type(c, "cd")                 // typed while waiting
    check(sink.out == "", "nothing committed yet")
    src.flush()                   // answers "a", "ab" (and then "c", "cd" are requested)
    check(sink.out == "AB", "pick applied to the right candidates")
    check(c.buffer == "cd", "keys typed meanwhile kept: \(c.buffer)")
}

print("stale answers are ignored")
do {
    let (c, src, _) = make()
    type(c, "ab")
    let first = src.pending.removeFirst()   // answer for "a" arrives after "ab" was typed
    first.1(.success([Candidate(text: "X", used: 1)]))
    check(c.candidates.isEmpty, "answer for 'a' not shown for buffer 'ab'")
    src.flush()
    check(c.candidates.first?.text == "<ab>", "answer for 'ab' shown")
}

print("backspace, escape, arrows")
do {
    let (c, src, sink) = make()
    src.table["ab"] = [Candidate(text: "1", used: 2), Candidate(text: "2", used: 2), Candidate(text: "3", used: 2)]
    type(c, "abc"); c.handle(.backspace); src.flush()
    check(c.buffer == "ab", "backspace edits the buffer")
    c.handle(.down); c.handle(.down); c.handle(.up)
    check(c.selected == 1, "arrows move the selection")
    c.handle(.space)
    check(sink.out == "2", "space commits the selected candidate")
    type(c, "xy"); c.handle(.escape)
    check(c.buffer.isEmpty && sink.out == "2", "escape cancels without committing")
    type(c, "a"); c.handle(.backspace)
    check(!c.isComposing, "deleting the last letter ends composing")
}

print("server unreachable")
do {
    let (c, src, sink) = make()
    src.failing = true
    type(c, "hello"); src.flush()
    if case .error = c.status { check(true, "status is error") } else { check(false, "status is error") }
    c.handle(.char("1"))
    check(sink.out == "" && c.buffer == "hello", "digit does nothing without candidates")
    c.handle(.enter)
    check(sink.out == "hello", "enter commits the raw buffer: \(sink.out)")
}

print("flushRaw commits the raw buffer")
do {
    let (c, _, sink) = make()
    type(c, "sok")
    c.flushRaw()
    check(sink.out == "sok" && !c.isComposing, "raw buffer committed")
}

print(failures == 0 ? "\nall tests passed" : "\n\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
