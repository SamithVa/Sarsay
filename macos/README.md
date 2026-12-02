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

## Engine: built in, no server

The IME links the native engine (`engine-rs/`, Rust, as `libsarsay.a`) and ships its
model inside the app (`Contents/Resources/sarsay.bin`, 21.5 MB), so it works offline
with about 0.3 ms per keystroke. `make` builds the Rust library first (needs `cargo`) and
copies the model from `engine-rs/model/sarsay.bin` (see `engine-rs/README.md` for how
to export or fetch it; `make MODEL=path/to/model.bin` picks another one).

The HTTP engine (`web/app.py`) is still available, for example to try
the neural reranker:

```bash
ssh -N -L 8765:localhost:8765 <server>   # if web/app.py runs on another machine
defaults write com.samithva.inputmethod.Sarsay Engine server
defaults write com.samithva.inputmethod.Sarsay ServerURL http://localhost:8765
```

`defaults delete com.samithva.inputmethod.Sarsay Engine` switches back to the built-in
engine (restart the IME: `pkill -x Sarsay`). A build without a model also falls back to
the server. Both sources implement the one-method `CandidateSource` protocol in
`Sources/CandidateSource.swift`; `CandidateSources.makeDefault()` picks one.

## Build and install

Needs the Xcode Command Line Tools (`xcode-select --install`) and Rust (`cargo`);
full Xcode is not required.

```bash
cd macos
make test        # composer unit tests, no server needed
make native-test # end-to-end conversions through the built-in engine and model
make live-test   # real candidates from the HTTP engine (tunnel must be up)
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
- `Sources/NativeCandidateSource.swift`: the built-in engine (C API of `engine-rs`)
  and the source selection.
- `Sources/HTTPCandidateSource.swift`: the HTTP engine client.
- `tools/`: icon generator and the input source registration helper.
