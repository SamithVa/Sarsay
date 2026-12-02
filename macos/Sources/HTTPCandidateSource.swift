import Foundation

/// Candidate source backed by the FastAPI engine in `web/app.py`.
///
///     POST {base}/api/decode  {"text": "<buffer>", "context": "<recent Khmer>"}
///     -> {"input": ..., "candidates": [{"text": ..., "used": n, "kind": ...}, ...]}
///
/// The server keeps one incremental decoder, so sending the whole buffer on every
/// keystroke is cheap (it pops back to the common prefix and pushes the rest).
final class HTTPCandidateSource: CandidateSource {
    let baseURL: URL
    private let session: URLSession

    init(baseURL: URL, timeout: TimeInterval = 2.0) {
        self.baseURL = baseURL
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = timeout
        cfg.timeoutIntervalForResource = timeout
        cfg.httpMaximumConnectionsPerHost = 2
        cfg.connectionProxyDictionary = [:]          // never route localhost through a proxy
        session = URLSession(configuration: cfg)
    }

    /// `defaults write com.samithva.inputmethod.Sarsay ServerURL http://localhost:8765`
    static func fromDefaults() -> HTTPCandidateSource {
        let raw = UserDefaults.standard.string(forKey: "ServerURL") ?? "http://localhost:8765"
        return HTTPCandidateSource(baseURL: URL(string: raw) ?? URL(string: "http://localhost:8765")!)
    }

    var hostDescription: String {
        var s = baseURL.host ?? baseURL.absoluteString
        if let p = baseURL.port { s += ":\(p)" }
        return s
    }

    func candidates(for buffer: String, context: String,
                    completion: @escaping (Result<[Candidate], CandidateError>) -> Void) {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/decode"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["text": buffer, "context": context])

        let host = hostDescription
        session.dataTask(with: req) { data, response, error in
            let result: Result<[Candidate], CandidateError>
            if let error = error {
                result = .failure(.unreachable("Can't reach the Sarsay server at \(host). "
                                               + "Is the SSH tunnel up? (\(error.localizedDescription))"))
            } else if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                result = .failure(.badResponse("Server at \(host) answered HTTP \(http.statusCode)."))
            } else if let data = data, let list = HTTPCandidateSource.parse(data) {
                result = .success(list)
            } else {
                result = .failure(.badResponse("Server at \(host) sent an unexpected reply."))
            }
            DispatchQueue.main.async { completion(result) }
        }.resume()
    }

    static func parse(_ data: Data) -> [Candidate]? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let raw = obj["candidates"] as? [[String: Any]] else { return nil }
        return raw.compactMap { c in
            guard let text = c["text"] as? String, let used = c["used"] as? Int else { return nil }
            return Candidate(text: text, used: used)
        }
    }
}
