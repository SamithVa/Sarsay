# Sarsay សរសេរ for macOS

A pinyin-style Khmer input method for macOS (InputMethodKit). Type romanized
Khmer without spaces; a floating window lists ranked candidates.

| Key | Action |
| --- | --- |
| letters, punctuation | add to the Latin buffer (shown underlined) |
| `1`–`9` | pick that candidate; a prefix candidate commits its part and keeps the rest of the buffer |
| `Space` / `Enter` | commit the highlighted candidate (#1 unless you moved it) |
| `↑` / `↓` / `Tab` | move the highlight |
| `Backspace` | edit the buffer |
| `Esc` | cancel the buffer |
| `Caps Lock` | switch English ↔ Sarsay, like Pinyin (light on = English, lowercase letters; Shift for capitals) |
| tap `Shift` | same toggle without Caps Lock (also in the input menu) |

While the engine is unreachable the window says so in red, and `Space`/`Enter`
commit the raw Latin you typed so you are never stuck.

## Prototype: candidates come from the engine over HTTP

For now the IME asks the Python engine (`web/app.py`, `POST /api/decode`) for
candidates. The engine runs on the GPU server; reach it with a tunnel:

```bash
ssh -N -L 8765:localhost:8765 wanshan@10.103.11.97
```

To point the IME elsewhere:

```bash
defaults write com.samithva.inputmethod.Sarsay ServerURL http://localhost:8765
```

The candidate source is behind a small protocol, `CandidateSource` in
`Sources/CandidateSource.swift`. A native engine (Swift or Rust with a
compressed LM) only has to implement its one method and be returned from
`Sarsay.source` in `Sources/InputController.swift`.

## Build and install

Needs only the Xcode Command Line Tools (`xcode-select --install`); full Xcode
is not required.

```bash
cd macos
make test        # composer unit tests, no server needed
make live-test   # real candidates from the engine (tunnel must be up)
make install     # builds, copies to ~/Library/Input Methods, registers it
```

Build products go to `macos/build/`, which git ignores.

## Enable it

1. Open **System Settings → Keyboard**.
2. Under **Text Input**, click **Edit…** next to *Input Sources*.
3. Click **+**, choose **Khmer** in the language list (or search "Sarsay"),
   select **Sarsay**, and click **Add**.
4. Switch to it from the input menu in the menu bar, or with `Ctrl-Space` /
   the Globe key.

If Caps Lock switches to ABC instead of toggling Sarsay's English mode, turn off
*Use the Caps Lock key to switch to and from ABC* in the same Input Sources
sheet. If Sarsay does not appear in the list, log out and back in once. After
`make install` on an update, switch to another input source and back (the old
process is stopped by the install).

## Layout

- `Sources/Composer.swift`: the key-handling state machine (buffer, candidates,
  selection, ordered key queue). Independent of InputMethodKit and unit tested.
- `Sources/InputController.swift`: maps key events to the composer, marked
  text, commits, Shift toggle and the input menu.
- `Sources/CandidatePanel.swift`: the floating candidate window.
- `Sources/HTTPCandidateSource.swift`: the prototype engine client.
- `tools/`: icon generator and the input source registration helper.
