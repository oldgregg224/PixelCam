//
//  CapturedPhotoMetadata.swift
//  PixelCam
//
//  Telemetry & EXIF metadata recorded for each computational capture, including
//  Before/After AI preview images and ANE neural enhancement telemetry.
//

import Foundation
import UIKit

public struct CapturedPhotoItem: Identifiable {
    public let id: UUID
    public let timestamp: Date
    public let previewImage: UIImage
    public let beforeAIImage: UIImage?
    public let fullSizeSDRImage: CGImage
    public let hdrGainMap: CGImage?
    public let rawLinearTextureKey: String?
    public let metadata: CaptureTelemetry
    public let localAssetIdentifier: String?

    public init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        previewImage: UIImage,
        beforeAIImage: UIImage? = nil,
        fullSizeSDRImage: CGImage,
        hdrGainMap: CGImage?,
        rawLinearTextureKey: String? = nil,
        metadata: CaptureTelemetry,
        localAssetIdentifier: String? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.previewImage = previewImage
        self.beforeAIImage = beforeAIImage
        self.fullSizeSDRImage = fullSizeSDRImage
        self.hdrGainMap = hdrGainMap
        self.rawLinearTextureKey = rawLinearTextureKey
        self.metadata = metadata
        self.localAssetIdentifier = localAssetIdentifier
    }
}

public struct CaptureTelemetry: Codable, Sendable {
    public let mode: CameraMode
    public let profileUsed: PixelLookProfile
    public let hdrPlusMode: HDRPlusMode
    public let mergedFrameCount: Int
    public let superResActive: Bool
    public let ultraHDRActive: Bool
    public let rawSaved: Bool
    public let iso: Float
    public let exposureDurationSeconds: Double
    public let focalLengthEquivalentMM: Int
    public let apertureFNumber: Float
    public let width: Int
    public let height: Int
    public let processingTimeMs: Int
    public let estimatedSNRBoostDB: Float
    public let astrophotographyTriggered: Bool
    public let neuralReport: NeuralEnhanceReport

    public var shutterDisplay: String {
        if exposureDurationSeconds >= 0.8 {
            return String(format: "%.1fs", exposureDurationSeconds)
        }
        let denom = max(Int(round(1.0 / max(exposureDurationSeconds, 1e-6))), 1)
        return "1/\(denom)s"
    }

    public var megapixelsDisplay: String {
        let mp = Double(width * height) / 1_000_000.0
        return String(format: "%.1f MP", mp)
    }
}

/// Real-time 64-bin RGB luminance histogram for Pro viewfinder & photo inspector
public struct LiveHistogramData: Equatable, Sendable {
    public let redBins: [Float]
    public let greenBins: [Float]
    public let blueBins: [Float]
    public let lumaBins: [Float]

    public static let empty = LiveHistogramData(
        redBins: Array(repeating: 0, count: 64),
        greenBins: Array(repeating: 0, count: 64),
        blueBins: Array(repeating: 0, count: 64),
        lumaBins: Array(repeating: 0, count: 64)
    )
}
