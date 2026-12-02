import Foundation

/// Candidate source backed by the native engine (`engine-rs`, linked as libsarsay.a)
/// and a model file shipped inside the app bundle. Runs fully on this Mac: no server,
/// no network.
///
/// The engine keeps one incremental decoder, so sending the whole buffer on every
/// keystroke costs about one key's work (well under a millisecond). All engine calls
/// run on one serial queue; results are delivered on the main queue.
final class NativeCandidateSource: CandidateSource {
    let modelPath: String
    private let queue = DispatchQueue(label: "com.samithva.inputmethod.Sarsay.engine", qos: .userInteractive)
    private var handle: EngineHandle?           // touched only on `queue`
    private var loadError: String?

    init(modelPath: String) {
        self.modelPath = modelPath
        queue.async { self.load() }             // a few hundred ms: keep it off the main thread
    }

    /// The model bundled in Contents/Resources/sarsay.bin, if this build has one.
    static func bundled() -> NativeCandidateSource? {
        guard let path = Bundle.main.path(forResource: "sarsay", ofType: "bin") else { return nil }
        return NativeCandidateSource(modelPath: path)
    }

    private func load() {
        var err = [CChar](repeating: 0, count: 512)
        if let e = sarsay_open(modelPath, &err, err.count) {
            handle = EngineHandle(e)
        } else {
            loadError = String(cString: err)
            NSLog("Sarsay: could not load model %@: %@", modelPath, loadError ?? "")
        }
    }

    func candidates(for buffer: String, context: String,
                    completion: @escaping (Result<[Candidate], CandidateError>) -> Void) {
        queue.async {
            let result: Result<[Candidate], CandidateError>
            if let e = self.handle?.ptr {
                var out: UnsafePointer<SarsayCandidate>?
                let n = sarsay_decode(e, buffer, context, &out)
                var list: [Candidate] = []
                if let out = out {
                    for i in 0..<n {
                        let c = out[i]
                        list.append(Candidate(text: String(cString: c.text), used: Int(c.used)))
                    }
                }
                result = .success(list)
            } else {
                result = .failure(.unreachable("Sarsay's built-in engine could not load its model "
                                               + "(\(self.loadError ?? "unknown error"))."))
            }
            DispatchQueue.main.async { completion(result) }
        }
    }
}

/// Owns the engine; closed when the source goes away (queued calls keep the source
/// alive, so this never runs while a call is in flight).
private final class EngineHandle {
    let ptr: OpaquePointer
    init(_ ptr: OpaquePointer) { self.ptr = ptr }
    deinit { sarsay_close(ptr) }
}

/// Picks the candidate source at startup.
///
///     defaults write com.samithva.inputmethod.Sarsay Engine server   # use the HTTP engine
///     defaults delete com.samithva.inputmethod.Sarsay Engine         # back to built-in
///
/// Built-in (native) is the default whenever the bundle carries a model.
enum CandidateSources {
    static func makeDefault() -> CandidateSource {
        let pref = UserDefaults.standard.string(forKey: "Engine") ?? "native"
        if pref != "server", let native = NativeCandidateSource.bundled() {
            return native
        }
        return HTTPCandidateSource.fromDefaults()
    }
}
