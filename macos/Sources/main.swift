import Cocoa
import InputMethodKit

// The input method runs as a background app. IMKServer registers the connection
// named in Info.plist; the system then creates one SarsayInputController per
// client text view.
let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
    ?? "com.samithva.inputmethod.Sarsay_Connection"
let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
withExtendedLifetime(server) {
    NSApplication.shared.run()
}
