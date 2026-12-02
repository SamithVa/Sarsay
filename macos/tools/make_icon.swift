// Draws the menu-bar icon (a Khmer "ស" in a rounded square) as a multi-size TIFF.
// Usage: swift make_icon.swift <out.tiff>
import Cocoa

let out = CommandLine.arguments[1]
var reps: [NSBitmapImageRep] = []
for px in [16, 32] {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
                               bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                               colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    rep.size = NSSize(width: 16, height: 16)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let box = NSRect(x: 0.5, y: 0.5, width: 15, height: 15)
    NSColor.black.setStroke()
    let path = NSBezierPath(roundedRect: box, xRadius: 3, yRadius: 3)
    path.lineWidth = 1
    path.stroke()
    let font = NSFont(name: "Khmer Sangam MN", size: 12) ?? NSFont.systemFont(ofSize: 12)
    let s = NSAttributedString(string: "ស", attributes: [.font: font, .foregroundColor: NSColor.black])
    let sz = s.size()
    s.draw(at: NSPoint(x: (16 - sz.width) / 2, y: (16 - sz.height) / 2 + 0.5))
    NSGraphicsContext.restoreGraphicsState()
    reps.append(rep)
}
let data = NSBitmapImageRep.tiffRepresentationOfImageReps(in: reps, using: .lzw, factor: 0)!
try! data.write(to: URL(fileURLWithPath: out))
