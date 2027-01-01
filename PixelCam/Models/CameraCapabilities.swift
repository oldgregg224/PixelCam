//
//  CameraCapabilities.swift
//  PixelCam
//
//  Runtime iPhone camera hardware probe: detects Ultra Wide, Wide (12MP / 48MP),
//  Telephoto (2x / 3x / 5x), LiDAR depth, and Bayer RAW capabilities automatically.
//

import AVFoundation
import Foundation

public struct LensOption: Identifiable, Equatable, Sendable {
    public let id: String
    public let displayLabel: String      // ".5", "1x", "2x", "3x", "5x"
    public let zoomFactor: CGFloat       // Display zoom relative to Wide (1.0)
    public let physicalDeviceType: AVCaptureDevice.DeviceType
    public let supports48MP: Bool
    public let isInSensorCrop: Bool

    public init(
        id: String,
        displayLabel: String,
        zoomFactor: CGFloat,
        physicalDeviceType: AVCaptureDevice.DeviceType,
        supports48MP: Bool = false,
        isInSensorCrop: Bool = false
    ) {
        self.id = id
        self.displayLabel = displayLabel
        self.zoomFactor = zoomFactor
        self.physicalDeviceType = physicalDeviceType
        self.supports48MP = supports48MP
        self.isInSensorCrop = isInSensorCrop
    }
}

public struct CameraCapabilities: Sendable {
    public let availableBackLenses: [LensOption]
    public let supports48MP: Bool
    public let supportsLiDAR: Bool
    public let supportsPortraitDepth: Bool
    public let maxSuperResZoom: CGFloat
    public let deviceSummary: String

    public static func detect() -> CameraCapabilities {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [
                .builtInUltraWideCamera,
                .builtInWideAngleCamera,
                .builtInTelephotoCamera,
                .builtInTripleCamera,
                .builtInDualWideCamera,
                .builtInDualCamera,
                .builtInLiDARDepthCamera
            ],
            mediaType: .video,
            position: .back
        )

        let devices = discovery.devices
        let hasUltraWide = devices.contains { $0.deviceType == .builtInUltraWideCamera }
        let wideDevice = devices.first { $0.deviceType == .builtInWideAngleCamera }
        let teleDevice = devices.first { $0.deviceType == .builtInTelephotoCamera }
        let hasLiDAR = devices.contains { $0.deviceType == .builtInLiDARDepthCamera }

        // Check if Wide camera supports 48MP (~8064x6048) via supportedMaxPhotoDimensions
        var supports48MP = false
        if let wide = wideDevice {
            for format in wide.formats {
                for dims in format.supportedMaxPhotoDimensions {
                    if dims.width >= 8000 {
                        supports48MP = true
                        break
                    }
                }
                if supports48MP { break }
            }
        }

        var lenses: [LensOption] = []
        if hasUltraWide {
            lenses.append(LensOption(
                id: "uw",
                displayLabel: ".5",
                zoomFactor: 0.5,
                physicalDeviceType: .builtInUltraWideCamera
            ))
        }

        lenses.append(LensOption(
            id: "wide",
            displayLabel: "1x",
            zoomFactor: 1.0,
            physicalDeviceType: .builtInWideAngleCamera,
            supports48MP: supports48MP
        ))

        // 2x optical-quality in-sensor crop (48MP iPhones) or Super Res 2x stop (just like Pixel!)
        lenses.append(LensOption(
            id: "crop2x",
            displayLabel: "2x",
            zoomFactor: 2.0,
            physicalDeviceType: .builtInWideAngleCamera,
            supports48MP: false,
            isInSensorCrop: true
        ))

        if let tele = teleDevice {
            // Estimate optical tele factor from virtual triple camera switchOverFactors if present
            let teleFactor = detectTelephotoFactor(allDevices: devices, tele: tele)
            let teleLabel = teleFactor >= 4.5 ? "5x" : (teleFactor >= 2.8 ? "3x" : "2.5x")
            lenses.append(LensOption(
                id: "tele",
                displayLabel: teleLabel,
                zoomFactor: teleFactor,
                physicalDeviceType: .builtInTelephotoCamera
            ))
        }

        let hasDepth = hasLiDAR || teleDevice != nil || devices.contains { $0.deviceType == .builtInDualWideCamera }
        let maxZoom: CGFloat = teleDevice != nil ? 30.0 : 10.0

        var parts: [String] = []
        if supports48MP { parts.append("48MP Bayer RAW") } else { parts.append("12MP Bayer RAW") }
        if hasUltraWide { parts.append("UW") }
        if teleDevice != nil { parts.append("Tele") }
        if hasLiDAR { parts.append("LiDAR") }

        return CameraCapabilities(
            availableBackLenses: lenses,
            supports48MP: supports48MP,
            supportsLiDAR: hasLiDAR,
            supportsPortraitDepth: hasDepth,
            maxSuperResZoom: maxZoom,
            deviceSummary: parts.joined(separator: " • ")
        )
    }

    private static func detectTelephotoFactor(
        allDevices: [AVCaptureDevice],
        tele: AVCaptureDevice
    ) -> CGFloat {
        if let triple = allDevices.first(where: { $0.deviceType == .builtInTripleCamera }),
           triple.virtualDeviceSwitchOverVideoZoomFactors.count >= 2 {
            // First switchover is UW->Wide (e.g. 2.0), second is Wide->Tele (e.g. 6.0 or 10.0)
            let uwToWide = CGFloat(truncating: triple.virtualDeviceSwitchOverVideoZoomFactors[0])
            let uwToTele = CGFloat(truncating: triple.virtualDeviceSwitchOverVideoZoomFactors[1])
            let relativeTele = uwToTele / max(uwToWide, 1.0)
            return (relativeTele * 2.0).rounded() / 2.0
        }
        // Fallback heuristic from field of view
        let fov = tele.activeFormat.videoFieldOfView
        if fov > 0 && fov < 22 { return 5.0 }
        if fov > 0 && fov < 32 { return 3.0 }
        return 2.5
    }
}
