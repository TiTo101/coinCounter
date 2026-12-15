import SwiftUI
import Vision

struct ContentView: View {
    @StateObject private var vm = CoinViewModel()
    @State private var showPicker = false
    @State private var sourceType: UIImagePickerController.SourceType = .camera

    var body: some View {
        NavigationStack {
            VStack(spacing: 24) {

                // MARK: - Image + bounding boxes
                Group {
                    if let image = vm.selectedImage {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                            .overlay(
                                GeometryReader { geo in
                                    ZStack(alignment: .topLeading) {
                                        ForEach(vm.observations, id: \.uuid) { obs in
                                            BoundingBoxView(observation: obs, imageSize: geo.size)
                                        }
                                    }
                                }
                            )
                    } else {
                        RoundedRectangle(cornerRadius: 16)
                            .fill(Color(.systemGray6))
                            .overlay(
                                VStack(spacing: 8) {
                                    Image(systemName: "camera.viewfinder")
                                        .font(.system(size: 48))
                                        .foregroundStyle(.secondary)
                                    Text("Take a photo of your coins")
                                        .foregroundStyle(.secondary)
                                }
                            )
                    }
                }
                .frame(maxWidth: .infinity)
                .frame(height: 360)
                .clipShape(RoundedRectangle(cornerRadius: 16))

                // MARK: - Total
                if vm.hasResult {
                    VStack(spacing: 8) {
                        Text(vm.totalText)
                            .font(.system(size: 56, weight: .bold, design: .rounded))
                        Text("^[\(vm.coinCount) coin](inflect: true)")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)

                        let sorted = vm.breakdown.sorted {
                            CoinDetector.coinCents[$0.key, default: 0] > CoinDetector.coinCents[$1.key, default: 0]
                        }
                        FlowLayout(spacing: 6) {
                            ForEach(sorted, id: \.key) { item in
                                Text("\(item.value)× \(CoinDetector.displayNames[item.key] ?? item.key)")
                                    .font(.caption.bold())
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(Color.blue.opacity(0.12))
                                    .clipShape(Capsule())
                            }
                        }
                        // Show a warning if there are unsure coins
                        if vm.unsureCount > 0 {
                            Label("^[\(vm.unsureCount) coin](inflect: true) could not be identified with certainty", systemImage: "questionmark.circle")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .transition(.opacity.combined(with: .scale))
                }

                Spacer()

                // MARK: - Buttons
                HStack(spacing: 12) {
                    ActionButton(title: "Camera", icon: "camera.fill", style: .primary) {
                        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
                            vm.errorMessage = "Camera not available"
                            return
                        }
                        sourceType = .camera
                        showPicker = true
                    }
                    ActionButton(title: "Library", icon: "photo.fill", style: .secondary) {
                        sourceType = .photoLibrary
                        showPicker = true
                    }
                    if vm.hasResult {
                        ActionButton(title: "Reset", icon: "arrow.counterclockwise", style: .secondary) {
                            withAnimation { vm.reset() }
                        }
                    }
                }
                .padding(.horizontal)
            }
            .padding()
            .navigationTitle("Coin Counter")
            .navigationBarTitleDisplayMode(.inline)
            .overlay(loadingOverlay)
            .animation(.easeInOut, value: vm.hasResult)
            .sensoryFeedback(.success, trigger: vm.hasResult) { _, new in new }
        }
        .sheet(isPresented: $showPicker) {
            ImagePicker(image: $vm.selectedImage, sourceType: sourceType)
                .ignoresSafeArea()
                .onDisappear { if vm.selectedImage != nil { vm.detect() } }
        }
        .alert("Error", isPresented: Binding(
            get: { vm.errorMessage != nil },
            set: { if !$0 { vm.errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) { }
        } message: {
            Text(vm.errorMessage ?? "")
        }
    }

    @ViewBuilder
    private var loadingOverlay: some View {
        if vm.isDetecting {
            Color.black.opacity(0.35)
                .ignoresSafeArea()
                .overlay(ProgressView().scaleEffect(1.5).tint(.white))
        }
    }

}

// MARK: - Small reusable components

enum ActionButtonStyle { case primary, secondary }

struct ActionButton: View {
    let title: String
    let icon: String
    let style: ActionButtonStyle
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .font(.subheadline.bold())
                .frame(maxWidth: .infinity)
                .padding(.vertical, 14)
                .background(style == .primary ? Color.blue : Color(.systemGray5))
                .foregroundStyle(style == .primary ? .white : .primary)
                .clipShape(RoundedRectangle(cornerRadius: 12))
        }
    }
}

/// Arrange coin tags in rows, from left to right, wrapping to the next line as needed
struct FlowLayout: Layout {
    var spacing: CGFloat = 8

    /// How much space the layout needs to fit all subviews within the given width
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(subviews: subviews, maxWidth: proposal.width ?? 0).size
    }

    /// Place every tag at its calculated position
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let arrangement = arrange(subviews: subviews, maxWidth: bounds.width)
        for (index, frame) in arrangement.frames.enumerated() {
            let position = CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY)
            subviews[index].place(at: position, proposal: ProposedViewSize(frame.size))
        }
    }

    /// Calculate the positions and sizes of all tags
    private func arrange(subviews: Subviews, maxWidth: CGFloat) -> (size: CGSize, frames: [CGRect]) {
        var currentX: CGFloat = 0
        var currentY: CGFloat = 0
        var rowHeight: CGFloat = 0
        var frames: [CGRect] = []

        for subview in subviews {
            let tagSize = subview.sizeThatFits(.unspecified)

            // If the current tag doesn't fit in the current row, move to the next row
            if currentX + tagSize.width > maxWidth && currentX > 0 {
                currentX = 0
                currentY += rowHeight + spacing
                rowHeight = 0
            }

            frames.append(CGRect(x: currentX, y: currentY, width: tagSize.width, height: tagSize.height))

            // Moving right for the next tag
            currentX += tagSize.width + spacing
            rowHeight = max(rowHeight, tagSize.height)
        }

        return (CGSize(width: maxWidth, height: currentY + rowHeight), frames)
    }
}
