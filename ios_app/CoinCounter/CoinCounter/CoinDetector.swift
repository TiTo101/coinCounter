import CoreML
import Vision
import UIKit

struct DetectionResult {
    let totalCents: Int
    let breakdown: [String: Int]
    let observations: [VNRecognizedObjectObservation]
}

class CoinDetector {

    static let coinCents: [String: Int] = [
        "1c": 1, "2c": 2, "5c": 5,
        "10c": 10, "20c": 20, "50c": 50,
        "1e": 100, "2e": 200,
    ]
    
    static let displayNames: [String: String] = [
        "1c": "1 Cent", "2c": "2 Cent", "5c": "5 Cent",
        "10c": "10 Cent", "20c": "20 Cent", "50c": "50 Cent",
        "1e": "1 €", "2e": "2 €"
    ]

    /// Minimum confidence to consider a detection
    /// Detections with confidence below this are ignored
    static let minConfidence: Float = 0.3
    /// Detections with confidence between minConfidence and sureConfidence are considered unsure
    static let sureConfidence: Float = 0.7

    private let vnModel: VNCoreMLModel

    init() throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        let mlModel = try best(configuration: config).model
        self.vnModel = try VNCoreMLModel(for: mlModel)
    }

    /// Detects coins in `image` and passes the total plus the single coin counts to `completion`
    /// Usure coins are included in the observations but not counted towards the total
    func detect(image: UIImage, completion: @escaping (DetectionResult) -> Void) {

        guard let cgImage = image.cgImage else {
            completion(DetectionResult(totalCents: 0, breakdown: [:], observations: []))
            return
        }

        let request = VNCoreMLRequest(model: vnModel) { req, _ in
            let observations = (req.results as? [VNRecognizedObjectObservation] ?? [])
                .filter { $0.confidence >= Self.minConfidence }

            var totalCents = 0
            var breakdown: [String: Int] = [:]

            for obs in observations {
                guard obs.confidence >= Self.sureConfidence else { continue }
                let label = obs.labels.first?.identifier ?? ""
                if let value = Self.coinCents[label] {
                    totalCents += value
                    breakdown[label, default: 0] += 1
                }
            }

            completion(DetectionResult(totalCents: totalCents, breakdown: breakdown,
                                       observations: observations))
        }

        request.imageCropAndScaleOption = .scaleFit

        let orientation = CGImagePropertyOrientation(image.imageOrientation)

        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: cgImage,
                                               orientation: orientation,
                                               options: [:])
            try? handler.perform([request])
        }
    }
}

// ensures that image orientation is correct
extension CGImagePropertyOrientation {
    init(_ ui: UIImage.Orientation) {
        switch ui {
        case .up:            self = .up
        case .down:          self = .down
        case .left:          self = .left
        case .right:         self = .right
        case .upMirrored:    self = .upMirrored
        case .downMirrored:  self = .downMirrored
        case .leftMirrored:  self = .leftMirrored
        case .rightMirrored: self = .rightMirrored
        @unknown default:    self = .up
        }
    }
}
