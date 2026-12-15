import SwiftUI
import Vision

/// Draws a labeled bounding ellipse around a detected coin
/// Unsure coins are drawn in gray with a dashed border with a "?" label
/// Sure coins are drawn in their respective colors with a solid border
struct BoundingBoxView: View {
    let observation: VNRecognizedObjectObservation
    let imageSize: CGSize

    private static let colors: [String: Color] = [
        "1c": .red,    "2c": .orange, "5c": .yellow,
        "10c": .green, "20c": .teal,  "50c": .blue,
        "1e": .indigo, "2e": .purple,
    ]

    private static let lightColors: Set<Color> = [
        .yellow, .teal, .white
    ]

    var body: some View {
        let box = observation.boundingBox
        let label = observation.labels.first?.identifier ?? "?"
        let isUnsure = observation.confidence < CoinDetector.sureConfidence
        let color = isUnsure ? .gray : (Self.colors[label] ?? .white)
        // Readable coin names for display
        let displayLabel = CoinDetector.displayNames[label] ?? label
        // Text color for the label based on the background color for better contrasts
        let textColor: Color = Self.lightColors.contains(color) ? .black : .white

        // Convert from Vision (bottom-left origin) to SwiftUI (top-left origin)
        let x = box.minX * imageSize.width
        let y = (1 - box.maxY) * imageSize.height
        let w = box.width  * imageSize.width
        let h = box.height * imageSize.height

        return ZStack(alignment: .top) {
            Ellipse()
                .stroke(color, style: StrokeStyle(lineWidth: 2, dash: isUnsure ? [6, 4] : []))
                .frame(width: w, height: h)

            Text(isUnsure ? "?" : displayLabel)
                .font(.caption2.bold())
                .padding(.horizontal, 4)
                .padding(.vertical, 2)
                .background(color)
                .foregroundStyle(textColor)
                .clipShape(Capsule())
                .offset(y: y < 18 ? 2 : -18)
        }
        .offset(x: x, y: y)
    }
}
