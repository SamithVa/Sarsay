import Foundation

/// One conversion candidate for the front of the Latin buffer.
///
/// `used` is how many characters of the buffer (counted in Unicode scalars, as
/// the Python engine counts them) the candidate covers. A candidate with
/// `used < buffer.count` is a prefix candidate: picking it commits `text` and
/// keeps the rest of the buffer for further typing.
struct Candidate: Equatable {
    let text: String
    let used: Int
}

enum CandidateError: Error, Equatable {
    /// The source could not be reached at all (tunnel down, server stopped).
    case unreachable(String)
    /// The source answered, but not with something we understand.
    case badResponse(String)

    var message: String {
        switch self {
        case .unreachable(let detail): return detail
        case .badResponse(let detail): return detail
        }
    }
}

/// Where candidates come from.
///
/// The prototype asks the Python engine over HTTP (`HTTPCandidateSource`).
/// A later native engine (Swift or Rust with a compressed LM) only has to
/// implement this one method.
///
/// Contract: `completion` is called exactly once, on the main queue.
protocol CandidateSource: AnyObject {
    func candidates(for buffer: String, context: String,
                    completion: @escaping (Result<[Candidate], CandidateError>) -> Void)
}
