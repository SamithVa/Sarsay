import Foundation

/// The keys the composer understands. The input controller maps NSEvents to these.
enum ComposerKey: Equatable {
    case char(Character)
    case space, enter, escape, backspace, up, down
}

enum ComposerStatus: Equatable {
    case idle
    case loading
    case ready
    case error(String)
}

protocol ComposerDelegate: AnyObject {
    /// Insert finished text into the client.
    func composerCommit(_ text: String)
    /// Buffer, candidates, selection or status changed: redraw marked text and the panel.
    func composerDidChange(_ composer: Composer)
}

/// Pinyin-style composition state machine, independent of InputMethodKit so it can
/// be tested on its own.
///
/// Keys are handled strictly in order. When a key needs candidates for the current
/// buffer (a pick, Space, Enter) and they have not arrived yet, the composer waits
/// for them and queues any keys typed in the meantime, so fast typing right after
/// a commit is never reordered or lost.
final class Composer {
    private(set) var buffer = ""
    private(set) var candidates: [Candidate] = []
    private(set) var selected = 0
    private(set) var status: ComposerStatus = .idle
    /// Recently committed text, sent to the engine as LM context.
    private(set) var context = ""

    weak var delegate: ComposerDelegate?
    var source: CandidateSource

    private var candidatesFor: String?   // buffer the current candidates/status belong to
    private var queue: [ComposerKey] = []
    private var waiting = false           // a queued key needs candidates for `buffer`
    private var seq = 0

    static let maxContext = 120

    init(source: CandidateSource) {
        self.source = source
    }

    var isComposing: Bool { !buffer.isEmpty || waiting || !queue.isEmpty }

    /// Feed one key. Returns true when the key was consumed.
    @discardableResult
    func handle(_ key: ComposerKey) -> Bool {
        if !isComposing {
            guard case .char = key else { return false }   // Space, Enter, arrows... belong to the app
        }
        queue.append(key)
        drain()
        return true
    }

    /// Commit whatever is typed as raw Latin (focus loss, switching to Latin mode).
    func flushRaw() {
        queue.removeAll()
        waiting = false
        if !buffer.isEmpty { commit(buffer) }
        clearBuffer()
    }

    /// Drop the composition without committing anything.
    func cancel() {
        queue.removeAll()
        waiting = false
        clearBuffer()
    }

    /// Forget the LM context (e.g. the user moved to another text field).
    func resetContext() { context = "" }

    // MARK: - Key processing

    private func drain() {
        while !waiting, !queue.isEmpty {
            let key = queue.removeFirst()
            if !process(key) {          // needs fresh candidates: put it back and wait
                queue.insert(key, at: 0)
                waiting = true
            }
        }
    }

    /// Returns false when the key has to wait for candidates of the current buffer.
    private func process(_ key: ComposerKey) -> Bool {
        if buffer.isEmpty {
            // Only reachable for keys queued behind a commit that emptied the buffer.
            switch key {
            case .char(let c): append(c)
            case .space: commit(" ")
            case .enter: commit("\n")
            default: break
            }
            return true
        }
        switch key {
        case .char(let c):
            if let d = c.wholeNumberValue, (1...9).contains(d), c.isASCII {
                return pick(d - 1, rawFallback: false)
            }
            append(c)
        case .space, .enter:
            return pick(selected, rawFallback: true)
        case .escape:
            clearBuffer()
        case .backspace:
            buffer.removeLast()
            if buffer.isEmpty { clearBuffer() } else { request() }
        case .down:
            if !candidates.isEmpty { selected = (selected + 1) % candidates.count; notify() }
        case .up:
            if !candidates.isEmpty { selected = (selected - 1 + candidates.count) % candidates.count; notify() }
        }
        return true
    }

    private func append(_ c: Character) {
        buffer.append(c)
        request()
    }

    private func pick(_ index: Int, rawFallback: Bool) -> Bool {
        guard candidatesFor == buffer else { return false }    // still loading
        if index < candidates.count {
            let c = candidates[index]
            commit(c.text)
            let rest = String(String.UnicodeScalarView(buffer.unicodeScalars.dropFirst(c.used)))
            buffer = rest
            if buffer.isEmpty { clearBuffer() } else { request() }
        } else if candidates.isEmpty && rawFallback {
            // Server down or no candidates: Space/Enter still lets the user get out.
            commit(buffer)
            clearBuffer()
        }
        return true
    }

    private func commit(_ text: String) {
        context = String((context + text).suffix(Composer.maxContext))
        delegate?.composerCommit(text)
    }

    private func clearBuffer() {
        seq += 1                 // ignore answers still in flight
        buffer = ""
        candidates = []
        candidatesFor = nil
        selected = 0
        status = .idle
        notify()
    }

    private func notify() { delegate?.composerDidChange(self) }

    // MARK: - Candidates

    private func request() {
        seq += 1
        let mySeq = seq, text = buffer
        status = .loading
        candidatesFor = nil
        notify()
        source.candidates(for: text, context: context) { [weak self] result in
            guard let self = self, mySeq == self.seq, text == self.buffer else { return }
            switch result {
            case .success(let list):
                self.candidates = list
                self.status = .ready
            case .failure(let err):
                self.candidates = []
                self.status = .error(err.message)
            }
            self.candidatesFor = text
            self.selected = 0
            self.notify()
            if self.waiting {
                self.waiting = false
                self.drain()
            }
        }
    }
}
