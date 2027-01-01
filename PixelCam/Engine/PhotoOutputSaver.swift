//
//  PhotoOutputSaver.swift
//  PixelCam
//
//  Saves processed PixelCam photos to the iOS Photo Library with:
//   - Native ISO 21496-1 / Apple Ultra HDR Gain Map embedding (HEIF or JPEG)
//   - Display P3 wide color gamut preservation
//   - Full EXIF / GPS / PixelCam computational metadata
//   - Optional paired 14-bit Bayer DNG saving (RAW + JPEG mode)
//

import CoreImage
import CoreLocation
import Foundation
import ImageIO
import Photos
import UIKit
import UniformTypeIdentifiers

public final class PhotoOutputSaver: @unchecked Sendable {
    private let ciContext: CIContext

    public init(ciContext: CIContext) {
        self.ciContext = ciContext
    }

    public func savePhoto(
        sdrImage: CGImage,
        hdrGainMap: CGImage?,
        rawDNGData: Data?,
        saveHEIF: Bool,
        useDisplayP3: Bool,
        location: CLLocation?,
        telemetry: CaptureTelemetry
    ) async throws -> String? {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(
                domain: "PixelCam.PhotoSaver",
                code: 403,
                userInfo: [NSLocalizedDescriptionKey: "Photo Library permission denied. Enable Photos access in iOS Settings."]
            )
        }

        let colorSpace = CGColorSpace(name: useDisplayP3 ? CGColorSpace.displayP3 : CGColorSpace.sRGB)
            ?? CGColorSpaceCreateDeviceRGB()
        var ciImage = CIImage(cgImage: sdrImage)

        // Attach rich EXIF + PixelCam computational notes
        let exifProps: [String: Any] = [
            kCGImagePropertyExifISOSpeedRatings as String: [Int(telemetry.iso)],
            kCGImagePropertyExifExposureTime as String: telemetry.exposureDurationSeconds,
            kCGImagePropertyExifFNumber as String: telemetry.apertureFNumber,
            kCGImagePropertyExifFocalLenIn35mmFilm as String: telemetry.focalLengthEquivalentMM,
            kCGImagePropertyExifUserComment as String:
                "PixelCam HDR+ (\(telemetry.profileUsed.rawValue), \(telemetry.mergedFrameCount) frames, +\(String(format: "%.1f", telemetry.estimatedSNRBoostDB))dB SNR)"
        ]
        var metadata: [String: Any] = [
            kCGImagePropertyExifDictionary as String: exifProps,
            kCGImagePropertyTIFFDictionary as String: [
                kCGImagePropertyTIFFSoftware as String: "PixelCam for iOS (HDR+ Engine)"
            ]
        ]
        if let loc = location {
            metadata[kCGImagePropertyGPSDictionary as String] = gpsDictionary(for: loc)
        }
        ciImage = ciImage.settingProperties(metadata)

        var options: [CIImageRepresentationOption: Any] = [
            CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.94
        ]

        // Embed genuine ISO 21496-1 Ultra HDR Gain Map on iOS 17+!
        if let gainMapCG = hdrGainMap {
            options[.hdrGainMapImage] = CIImage(cgImage: gainMapCG)
        }

        let encodedData: Data?
        let fileExt: String
        if saveHEIF {
            encodedData = ciContext.heifRepresentation(
                of: ciImage,
                format: .RGBA8,
                colorSpace: colorSpace,
                options: options
            )
            fileExt = "heic"
        } else {
            encodedData = ciContext.jpegRepresentation(
                of: ciImage,
                colorSpace: colorSpace,
                options: options
            )
            fileExt = "jpg"
        }

        guard let imageData = encodedData else {
            throw NSError(
                domain: "PixelCam.PhotoSaver",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to encode processed image with Ultra HDR Gain Map."]
            )
        }

        var createdIdentifier: String?
        try await PHPhotoLibrary.shared().performChanges {
            let request = PHAssetCreationRequest.forAsset()
            let photoOptions = PHAssetResourceCreationOptions()
            photoOptions.originalFilename = "PXL_\(Self.pixelTimestampFilename()).\(fileExt)"
            request.addResource(with: .photo, data: imageData, options: photoOptions)

            if let dngData = rawDNGData {
                let dngOptions = PHAssetResourceCreationOptions()
                dngOptions.originalFilename = "PXL_\(Self.pixelTimestampFilename()).dng"
                request.addResource(with: .alternatePhoto, data: dngData, options: dngOptions)
            }
            if let loc = location {
                request.location = loc
            }
            createdIdentifier = request.placeholderForCreatedAsset?.localIdentifier
        }

        return createdIdentifier
    }

    public func saveVideo(at fileURL: URL, location: CLLocation?) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return }
        try await PHPhotoLibrary.shared().performChanges {
            let request = PHAssetCreationRequest.forAsset()
            let opts = PHAssetResourceCreationOptions()
            opts.originalFilename = "PXL_\(Self.pixelTimestampFilename()).mov"
            opts.shouldMoveFile = true
            request.addResource(with: .video, fileURL: fileURL, options: opts)
            if let loc = location {
                request.location = loc
            }
        }
    }

    /// Google Pixel's authentic `PXL_YYYYMMDD_HHMMSSmmm` naming convention!
    public static func pixelTimestampFilename(date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd_HHmmssSSS"
        formatter.timeZone = TimeZone(identifier: "UTC")
        return formatter.string(from: date)
    }

    private func gpsDictionary(for location: CLLocation) -> [String: Any] {
        let lat = location.coordinate.latitude
        let lon = location.coordinate.longitude
        return [
            kCGImagePropertyGPSLatitude as String: abs(lat),
            kCGImagePropertyGPSLatitudeRef as String: lat >= 0 ? "N" : "S",
            kCGImagePropertyGPSLongitude as String: abs(lon),
            kCGImagePropertyGPSLongitudeRef as String: lon >= 0 ? "E" : "W",
            kCGImagePropertyGPSAltitude as String: abs(location.altitude),
            kCGImagePropertyGPSAltitudeRef as String: location.altitude >= 0 ? 0 : 1
        ]
    }
}
