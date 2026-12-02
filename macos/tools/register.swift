// Registers the installed input method with Text Input Sources so it shows up in
// System Settings > Keyboard > Input Sources without logging out. It does not
// enable or select it; the user does that.
// Usage: register <path/to/Sarsay.app>
import Carbon
import Foundation

let url = URL(fileURLWithPath: CommandLine.arguments[1]) as CFURL
let err = TISRegisterInputSource(url)
if err != noErr {
    FileHandle.standardError.write("TISRegisterInputSource failed: \(err)\n".data(using: .utf8)!)
    exit(1)
}
let filter = [kTISPropertyBundleID as String: "com.samithva.inputmethod.Sarsay"] as CFDictionary
let found = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
print("registered; input sources with this bundle id: \(found.count)")
