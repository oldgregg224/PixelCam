//
//  CameraMode.swift
//  PixelCam
//
//  Exact Google Pixel Camera 9.x mode taxonomy for Photo and Video decks.
//

import Foundation

public enum CaptureCategory: String, CaseIterable, Codable, Sendable {
    case photo = "Photo"
    case video = "Video"
}

public enum CameraMode: String, CaseIterable, Identifiable, Codable, Sendable {
    // Photo modes (exact Pixel 9 / 10 Pro order)
    case actionPan    = "Action Pan"
    case longExposure = "Long Exposure"
    case portrait     = "Portrait"
    case photo        = "Photo"
    case nightSight   = "Night Sight"
    case panorama     = "Panorama"

    // Video modes
    case video        = "Video"
    case pan          = "Pan"
    case slowMotion   = "Slow Motion"
    case timeLapse    = "Time Lapse"

    public var id: String { rawValue }

    public var category: CaptureCategory {
        switch self {
        case .actionPan, .longExposure, .portrait, .photo, .nightSight, .panorama:
            return .photo
        case .video, .pan, .slowMotion, .timeLapse:
            return .video
        }
    }

    public static var photoModes: [CameraMode] {
        [.actionPan, .longExposure, .portrait, .photo, .nightSight, .panorama]
    }

    public static var videoModes: [CameraMode] {
        [.video, .pan, .slowMotion, .timeLapse]
    }

    public var iconName: String {
        switch self {
        case .actionPan:    return "figure.run"
        case .longExposure: return "sparkles"
        case .portrait:     return "person.crop.rectangle"
        case .photo:        return "camera.aperture"
        case .nightSight:   return "moon.stars.fill"
        case .panorama:     return "pano"
        case .video:        return "video.fill"
        case .pan:          return "film"
        case .slowMotion:   return "slowmo"
        case .timeLapse:    return "timelapse"
        }
    }

    public var subtitleHint: String {
        switch self {
        case .actionPan:    return "Add creative blur to moving backgrounds"
        case .longExposure: return "Silky motion blur for water & light trails"
        case .portrait:     return "Optical depth bokeh with Real Tone"
        case .photo:        return "HDR+ multi-frame Bayer RAW fusion"
        case .nightSight:   return "Hold still for bright, low-noise night photos"
        case .panorama:     return "Sweep smoothly to capture wide scenes"
        case .video:        return "4K HDR stabilized video"
        case .pan:          return "Cinematic 2x smooth panning"
        case .slowMotion:   return "120 / 240 fps high-speed capture"
        case .timeLapse:    return "Speed up long scenes cleanly"
        }
    }

    public var supportsBurstHDRPlus: Bool {
        switch self {
        case .photo, .portrait, .nightSight:
            return true
        default:
            return false
        }
    }
}

public enum AspectRatioOption: String, CaseIterable, Codable, Sendable {
    case full4x3  = "4:3"
    case wide16x9 = "16:9"

    public var displayTitle: String {
        switch self {
        case .full4x3:  return "Full image (4:3)"
        case .wide16x9: return "Wide crop (16:9)"
        }
    }

    public var shortLabel: String { rawValue }

    /// Portrait height / width ratio for the viewfinder mask
    public var portraitAspectRatio: Double {
        switch self {
        case .full4x3:  return 3.0 / 4.0
        case .wide16x9: return 9.0 / 16.0
        }
    }
}

public enum FlashOption: String, CaseIterable, Codable, Sendable {
    case off  = "Off"
    case auto = "Auto"
    case on   = "On"

    public var iconName: String {
        switch self {
        case .off:  return "bolt.slash.fill"
        case .auto: return "bolt.badge.automatic.fill"
        case .on:   return "bolt.fill"
        }
    }
}

public enum TimerOption: Int, CaseIterable, Codable, Sendable {
    case off   = 0
    case sec3  = 3
    case sec5  = 5
    case sec10 = 10

    public var label: String {
        self == .off ? "Off" : "\(rawValue)s"
    }

    public var iconName: String {
        switch self {
        case .off:   return "timer"
        case .sec3:  return "3.circle.fill"
        case .sec5:  return "5.circle.fill"
        case .sec10: return "10.circle.fill"
        }
    }
}

public enum AutoNightSightOption: String, CaseIterable, Codable, Sendable {
    case auto = "Auto"
    case off  = "Off"
}

public enum TopShotOption: String, CaseIterable, Codable, Sendable {
    case off  = "Off"
    case auto = "Auto"
    case on   = "On"
}

public enum MacroFocusOption: String, CaseIterable, Codable, Sendable {
    case auto = "Auto"
    case on   = "On"
    case off  = "Off"
}

public enum ResolutionOption: String, CaseIterable, Codable, Sendable {
    case mp12 = "12 MP"
    case mp48 = "48 MP"

    public var subtitle: String {
        switch self {
        case .mp12: return "Quad-binned 12 MP (fastest HDR+ & lowest noise)"
        case .mp48: return "Full 48 MP Bayer RAW (Pro iPhones, max detail)"
        }
    }
}

public enum RawOutputOption: String, CaseIterable, Codable, Sendable {
    case processedOnly = "JPEG/HEIF"
    case rawPlusJpeg   = "RAW + JPEG"
}

public enum LensSelectionOption: String, CaseIterable, Codable, Sendable {
    case auto   = "Auto"
    case manual = "Manual"
}

public enum GridTypeOption: String, CaseIterable, Codable, Sendable {
    case none        = "No grid"
    case threeByThree = "3x3"
    case fourByFour  = "4x4"
    case goldenRatio = "Golden ratio"
}

public enum VolumeKeyAction: String, CaseIterable, Codable, Sendable {
    case shutter = "Shutter"
    case zoom    = "Zoom"
    case volume  = "Volume"
}

public enum DoubleTapAction: String, CaseIterable, Codable, Sendable {
    case zoom         = "Zoom"
    case switchCamera = "Switch camera"
    case off          = "Off"
}

public enum ProControlTool: String, CaseIterable, Identifiable, Sendable {
    case brightness   = "Brightness"
    case shadows      = "Shadows"
    case whiteBalance = "White Balance"
    case focus        = "Focus"
    case shutterSpeed = "Shutter Speed"
    case iso          = "ISO"

    public var id: String { rawValue }

    public var sfSymbol: String {
        switch self {
        case .brightness:   return "sun.max"
        case .shadows:      return "circle.lefthalf.filled"
        case .whiteBalance: return "thermometer.medium"
        case .focus:        return "scope"
        case .shutterSpeed: return "timer"
        case .iso:          return "dial.low"
        }
    }
}
