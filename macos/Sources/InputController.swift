import Cocoa
import InputMethodKit

/// Process-wide state shared by every input controller (one per client text view).
enum Sarsay {
    /// English (Latin passthrough): keys go straight to the app. Toggled by Caps Lock,
    /// by tapping Shift, or from the input menu.
    static var latinMode = NSEvent.modifierFlags.contains(.capsLock)
    /// Last Caps Lock state seen, so only a change of it switches modes.
    static var capsLockOn = NSEvent.modifierFlags.contains(.capsLock)
    static let source: CandidateSource = HTTPCandidateSource.fromDefaults()
}

@objc(SarsayInputController)
final class SarsayInputController: IMKInputController, ComposerDelegate {
    private lazy var composer: Composer = {
        let c = Composer(source: Sarsay.source)
        c.delegate = self
        return c
    }()

    /// Shift pressed on its own (no key typed while held) toggles Latin mode on release.
    private var shiftArmed = false
    /// Briefly shows "Latin" / "ខ្មែរ" after a toggle.
    private var modeHint: String?

    // MARK: - Events

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.flagsChanged.rawValue)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event = event else { return false }
        let mods = event.modifierFlags.intersection(.deviceIndependentFlagsMask)

        if event.type == .flagsChanged {
            // Caps Lock switches English <-> Sarsay, like Pinyin's Caps Lock to ABC.
            let caps = mods.contains(.capsLock)
            if caps != Sarsay.capsLockOn {
                Sarsay.capsLockOn = caps
                shiftArmed = false
                setLatinMode(caps)
                return false
            }
            let onlyShift = mods.subtracting([.capsLock, .numericPad, .function]) == .shift
            if onlyShift {
                shiftArmed = true
            } else {
                if shiftArmed && mods.subtracting([.capsLock, .numericPad, .function]).isEmpty {
                    toggleLatinMode()
                }
                shiftArmed = false
            }
            return false
        }
        guard event.type == .keyDown else { return false }
        shiftArmed = false

        if Sarsay.latinMode { return insertLatin(event, mods: mods) }
        if !mods.intersection([.command, .control, .option]).isEmpty {
            return false       // shortcuts belong to the app; the buffer stays as it is
        }

        let key: ComposerKey?
        switch event.keyCode {
        case 36, 76: key = .enter
        case 49: key = .space
        case 53: key = .escape
        case 51: key = .backspace
        case 125, 48: key = .down          // Down, Tab
        case 126: key = .up
        case 123, 124, 117, 115, 119, 116, 121:   // Left/Right/Del/Home/End/PgUp/PgDn
            return composer.isComposing    // swallow while composing so the caret stays put
        default:
            if let chars = event.characters, chars.count == 1, let ch = chars.first,
               let scalar = ch.unicodeScalars.first, scalar.value >= 0x21, scalar.value != 0x7F,
               scalar.value < 0xF700 {     // 0xF700+ are function-key pseudo characters
                key = .char(ch)
            } else {
                key = nil
            }
        }
        guard let k = key else { return composer.isComposing }
        return composer.handle(k)
    }

    // MARK: - Lifecycle

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        composer.resetContext()
        let caps = NSEvent.modifierFlags.contains(.capsLock)   // may have changed while away
        if caps != Sarsay.capsLockOn {
            Sarsay.capsLockOn = caps
            Sarsay.latinMode = caps
        }
    }

    override func deactivateServer(_ sender: Any!) {
        composer.flushRaw()
        CandidatePanel.shared.hide()
        super.deactivateServer(sender)
    }

    override func commitComposition(_ sender: Any!) {
        composer.flushRaw()
    }

    // MARK: - ComposerDelegate

    func composerCommit(_ text: String) {
        client()?.insertText(text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
    }

    func composerDidChange(_ composer: Composer) {
        guard let client = client() else { return }
        let buf = composer.buffer
        client.setMarkedText(buf, selectionRange: NSRange(location: (buf as NSString).length, length: 0),
                             replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
        refreshPanel()
    }

    private func refreshPanel() {
        guard let client = client() else { return }
        var status: String?
        var isError = false
        switch composer.status {
        case .error(let msg): status = msg; isError = true
        default: break
        }
        if composer.buffer.isEmpty && status == nil, let hint = modeHint {
            status = hint
        }
        if composer.buffer.isEmpty && modeHint == nil {
            CandidatePanel.shared.hide()
            return
        }
        var rect = NSRect.zero
        client.attributes(forCharacterIndex: 0, lineHeightRectangle: &rect)
        CandidatePanel.shared.show(buffer: composer.buffer, candidates: composer.candidates,
                                   selected: composer.selected, status: status,
                                   statusIsError: isError, caret: rect)
    }

    // MARK: - Latin mode and menu

    /// In English mode keys go to the app unchanged, except that Caps Lock (which is
    /// what put us in English mode) does not uppercase letters: like ABC after
    /// Pinyin's Caps Lock switch, you get lowercase, and Shift for capitals.
    private func insertLatin(_ event: NSEvent, mods: NSEvent.ModifierFlags) -> Bool {
        guard mods.contains(.capsLock),
              mods.intersection([.command, .control, .option]).isEmpty,
              let typed = event.characters, typed.count == 1, typed.first!.isLetter,
              let plain = event.characters(byApplyingModifiers: mods.subtracting(.capsLock)),
              plain != typed else { return false }
        client()?.insertText(plain, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
        return true
    }

    private func toggleLatinMode() { setLatinMode(!Sarsay.latinMode) }

    private func setLatinMode(_ on: Bool) {
        guard on != Sarsay.latinMode else { return }
        Sarsay.latinMode = on
        if Sarsay.latinMode { composer.flushRaw() }
        modeHint = Sarsay.latinMode ? "A  English" : "ក  សរសេរ Sarsay"
        refreshPanel()
        let hint = modeHint
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { [weak self] in
            guard let self = self, self.modeHint == hint else { return }
            self.modeHint = nil
            self.refreshPanel()
        }
    }

    override func menu() -> NSMenu! {
        let m = NSMenu()
        let latin = NSMenuItem(title: "English (Caps Lock or tap Shift)",
                               action: #selector(menuToggleLatin(_:)), keyEquivalent: "")
        latin.state = Sarsay.latinMode ? .on : .off
        m.addItem(latin)
        m.addItem(.separator())
        let host = (Sarsay.source as? HTTPCandidateSource)?.hostDescription ?? "built-in"
        m.addItem(NSMenuItem(title: "Engine: \(host)", action: nil, keyEquivalent: ""))
        return m
    }

    @objc func menuToggleLatin(_ sender: Any?) { toggleLatinMode() }
}
