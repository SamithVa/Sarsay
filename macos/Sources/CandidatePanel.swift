import Cocoa

/// Floating, non-activating candidate list drawn under the insertion point.
final class CandidatePanel {
    static let shared = CandidatePanel()

    private let panel: NSPanel
    private let stack = NSStackView()
    private let effect = NSVisualEffectView()

    private let khmerFont = NSFont(name: "Khmer Sangam MN", size: 19) ?? NSFont.systemFont(ofSize: 19)
    private let numberFont = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
    private let restFont = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
    private let statusFont = NSFont.systemFont(ofSize: 12)

    private init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 200, height: 40),
                        styleMask: [.nonactivatingPanel, .borderless],
                        backing: .buffered, defer: true)
        panel.level = .popUpMenu
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]

        effect.material = .popover
        effect.state = .active
        effect.wantsLayer = true
        effect.layer?.cornerRadius = 10
        effect.layer?.masksToBounds = true

        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 2
        stack.edgeInsets = NSEdgeInsets(top: 6, left: 6, bottom: 6, right: 8)
        stack.translatesAutoresizingMaskIntoConstraints = false
        effect.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: effect.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: effect.trailingAnchor),
            stack.topAnchor.constraint(equalTo: effect.topAnchor),
            stack.bottomAnchor.constraint(equalTo: effect.bottomAnchor),
        ])
        panel.contentView = effect
    }

    func hide() { panel.orderOut(nil) }

    /// - Parameters:
    ///   - caret: the line rectangle of the insertion point, in screen coordinates.
    ///   - status: a message shown under the list (errors, Latin mode); nil for none.
    func show(buffer: String, candidates: [Candidate], selected: Int,
              status: String?, statusIsError: Bool, caret: NSRect) {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        let scalars = Array(buffer.unicodeScalars)

        for (i, c) in candidates.prefix(9).enumerated() {
            let rest = c.used < scalars.count
                ? String(String.UnicodeScalarView(scalars[c.used...])) : ""
            stack.addArrangedSubview(row(number: i + 1, text: c.text, rest: rest, selected: i == selected))
        }
        if let status = status {
            let label = NSTextField(wrappingLabelWithString: status)
            label.font = statusFont
            label.textColor = statusIsError ? .systemRed : .secondaryLabelColor
            label.preferredMaxLayoutWidth = 320
            let pad = NSStackView(views: [label])
            pad.edgeInsets = NSEdgeInsets(top: 2, left: 6, bottom: 2, right: 2)
            stack.addArrangedSubview(pad)
        }
        if stack.arrangedSubviews.isEmpty { hide(); return }
        for v in stack.arrangedSubviews {      // full-width rows so the highlight spans the panel
            v.trailingAnchor.constraint(equalTo: stack.trailingAnchor, constant: -8).isActive = true
        }

        stack.layoutSubtreeIfNeeded()
        let size = stack.fittingSize
        var origin = NSPoint(x: caret.minX, y: caret.minY - size.height - 4)
        let screen = NSScreen.screens.first(where: { $0.frame.contains(caret.origin) }) ?? NSScreen.main
        if let vis = screen?.visibleFrame {
            if origin.y < vis.minY { origin.y = caret.maxY + 4 }          // no room below: go above
            origin.x = min(max(origin.x, vis.minX), vis.maxX - size.width)
        }
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        panel.orderFrontRegardless()
    }

    private func row(number: Int, text: String, rest: String, selected: Bool) -> NSView {
        let n = NSTextField(labelWithString: "\(number)")
        n.font = numberFont
        n.alignment = .center
        n.textColor = selected ? .white : .secondaryLabelColor
        n.wantsLayer = true
        n.layer?.cornerRadius = 4
        n.layer?.backgroundColor = selected ? NSColor.controlAccentColor.cgColor : NSColor.clear.cgColor
        n.widthAnchor.constraint(equalToConstant: 18).isActive = true

        let t = NSTextField(labelWithString: text)
        t.font = khmerFont
        t.textColor = .labelColor

        var views: [NSView] = [n, t]
        if !rest.isEmpty {
            let r = NSTextField(labelWithString: rest)
            r.font = restFont
            r.textColor = .tertiaryLabelColor
            views.append(r)
        }
        let h = NSStackView(views: views)
        h.orientation = .horizontal
        h.alignment = .centerY
        h.spacing = 8
        h.edgeInsets = NSEdgeInsets(top: 1, left: 4, bottom: 1, right: 6)
        if selected {
            h.wantsLayer = true
            h.layer?.cornerRadius = 6
            h.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.15).cgColor
        }
        return h
    }
}
