import SwiftUI
import Combine
import Vision

class CoinViewModel: ObservableObject {
    @Published var selectedImage: UIImage?
    @Published var result: DetectionResult?
    @Published var isDetecting = false
    @Published var errorMessage: String?

    private let detector: CoinDetector?

    init() {
        do {
            self.detector = try CoinDetector()
        } catch {
            self.detector = nil
            self.errorMessage = "CoinDetector initialization failed: \(error.localizedDescription)"
        }
    }

    var totalCents: Int { result?.totalCents ?? 0 }
    var breakdown: [String: Int] { result?.breakdown ?? [:] }
    var observations: [VNRecognizedObjectObservation] { result?.observations ?? [] }
    var hasResult: Bool { result != nil }
    /// The number of coins with confidence below the sure threshold
    var unsureCount: Int {
        observations.filter { $0.confidence < CoinDetector.sureConfidence }.count
    }
    /// The total number of coins detected (unsure coins excluded)
    var coinCount: Int { breakdown.values.reduce(0, +) }
    /// The value of the sum of all surely detected coins, formatted as currency, e.g., "1,23 €"
    var totalText: String { (Double(totalCents) / 100).formatted(.currency(code: "EUR")) }

    /// Runs the coin detection on a selected image
    func detect() {
        guard let image = selectedImage else { return }
        guard let detector else {
            errorMessage = "Coin detector not available"
            return
        }
        errorMessage = nil
        isDetecting = true
        result = nil

        detector.detect(image: image) { [weak self] detectionResult in
            DispatchQueue.main.async {
                self?.result = detectionResult
                self?.isDetecting = false
            }
        }
    }

    /// Clears the selected image, detection result, and any error message
    func reset() {
        selectedImage = nil
        result = nil
        errorMessage = nil
    }
}
