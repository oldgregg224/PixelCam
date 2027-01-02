//
//  PixelSettings.swift
//  PixelCam
//
//  Complete Google Pixel Camera settings model + LibPatcher Pro computational tuning
//  engine with shareable JSON configuration import/export (like GCam XML, upgraded).
//

import Foundation
import Combine

// MARK: - HDR+ Pipeline Mode

public enum HDRPlusMode: String, CaseIterable, Codable, Identifiable, Sendable {
    case hdrPlusZSL      = "HDR+ (ZSL)"
    case hdrPlusEnhanced = "HDR+ Enhanced"
    case nightSightStack = "Night Sight Stack"

    public var id: String { rawValue }

    public var defaultFrameCount: Int {
        switch self {
        case .hdrPlusZSL:      return 7
        case .hdrPlusEnhanced: return 12
        case .nightSightStack: return 18
        }
    }

    public var description: String {
        switch self {
        case .hdrPlusZSL:
            return "Zero-shutter-lag multi-frame merge for instant Pixel shots"
        case .hdrPlusEnhanced:
            return "Full 14-bit Bayer RAW bracket burst (underexposed anchor + shadow frames)"
        case .nightSightStack:
            return "Deep low-light & astrophotography Bayer RAW align-and-merge"
        }
    }
}

// MARK: - Iconic Pixel Rendering Profiles

public enum PixelLookProfile: String, CaseIterable, Codable, Identifiable, Sendable {
    case pixel9Modern  = "Pixel 9/10 Modern"
    case pixel4Classic = "Pixel 4/5 Classic"
    case pixel2Vintage = "Pixel 2 XL Iconic"
    case naturalFilm   = "Natural Film RAW"
    case custom        = "Custom (LibPatcher)"

    public var id: String { rawValue }

    public var summary: String {
        switch self {
        case .pixel9Modern:
            return "Balanced HDR+ local contrast, accurate Real Tone skin, clean neutral AWB & Ultra HDR pop"
        case .pixel4Classic:
            return "Marc Levoy era look: deeper shadows, punchy micro-contrast, crisp cool-neutral whites"
        case .pixel2Vintage:
            return "High-drama HDR+ contrast, deep ink blacks, micro-texture pop & subtle fine film grain"
        case .naturalFilm:
            return "Pure multi-frame Bayer noise reduction with minimal sharpening & organic tonal roll-off"
        case .custom:
            return "Your custom LibPatcher parameters"
        }
    }

    public var defaultTuning: LibPatcherConfig {
        switch self {
        case .pixel9Modern:
            return LibPatcherConfig(
                frameCount: 10,
                highlightProtectEV: -0.75,
                localToneStrength: 0.78,
                shadowLiftGain: 3.8,
                blackPoint: 0.018,
                sCurveStrength: 0.52,
                microContrast: 0.28,
                lumaDenoise: 0.24,
                chromaDenoise: 0.85,
                sharpenAmount: 0.42,
                sharpenThreshold: 0.012,
                wbCoolBias: 0.08,
                saturation: 1.05,
                vibrance: 0.14,
                realToneStrength: 0.92,
                grainAmount: 0.004,
                superResSharpness: 1.15,
                ultraHDRHeadroom: 2.5
            )
        case .pixel4Classic:
            return LibPatcherConfig(
                frameCount: 12,
                highlightProtectEV: -1.0,
                localToneStrength: 0.88,
                shadowLiftGain: 3.1,
                blackPoint: 0.032,
                sCurveStrength: 0.72,
                microContrast: 0.42,
                lumaDenoise: 0.18,
                chromaDenoise: 0.82,
                sharpenAmount: 0.52,
                sharpenThreshold: 0.010,
                wbCoolBias: 0.13,
                saturation: 1.08,
                vibrance: 0.18,
                realToneStrength: 0.75,
                grainAmount: 0.008,
                superResSharpness: 1.25,
                ultraHDRHeadroom: 2.2
            )
        case .pixel2Vintage:
            return LibPatcherConfig(
                frameCount: 12,
                highlightProtectEV: -1.2,
                localToneStrength: 0.95,
                shadowLiftGain: 2.7,
                blackPoint: 0.042,
                sCurveStrength: 0.84,
                microContrast: 0.52,
                lumaDenoise: 0.14,
                chromaDenoise: 0.78,
                sharpenAmount: 0.58,
                sharpenThreshold: 0.009,
                wbCoolBias: 0.16,
                saturation: 1.06,
                vibrance: 0.16,
                realToneStrength: 0.65,
                grainAmount: 0.012,
                superResSharpness: 1.30,
                ultraHDRHeadroom: 2.0
            )
        case .naturalFilm:
            return LibPatcherConfig(
                frameCount: 10,
                highlightProtectEV: -0.6,
                localToneStrength: 0.52,
                shadowLiftGain: 2.8,
                blackPoint: 0.012,
                sCurveStrength: 0.34,
                microContrast: 0.15,
                lumaDenoise: 0.12,
                chromaDenoise: 0.70,
                sharpenAmount: 0.18,
                sharpenThreshold: 0.018,
                wbCoolBias: 0.05,
                saturation: 1.00,
                vibrance: 0.08,
                realToneStrength: 0.90,
                grainAmount: 0.010,
                superResSharpness: 0.95,
                ultraHDRHeadroom: 2.0
            )
        case .custom:
            return PixelLookProfile.pixel9Modern.defaultTuning
        }
    }
}

// MARK: - LibPatcher Fine-Tuning Parameters ("Better than GCam")

public struct LibPatcherConfig: Codable, Equatable, Sendable {
    public var frameCount: Int             // 5 ... 30 frames
    public var highlightProtectEV: Float   // -2.0 ... 0.0 EV underexposure anchor
    public var localToneStrength: Float    // 0.0 ... 1.0 Laplacian exposure fusion strength
    public var shadowLiftGain: Float       // 1.5 ... 7.0 virtual long-exposure gain
    public var blackPoint: Float           // 0.0 ... 0.06 Pixel deep shadow anchor
    public var sCurveStrength: Float       // 0.0 ... 1.0 Pixel contrast curve
    public var microContrast: Float        // 0.0 ... 0.65 clarity/dehaze pop
    public var lumaDenoise: Float          // 0.0 ... 0.85 luminance bilateral denoise
    public var chromaDenoise: Float        // 0.0 ... 1.2 color blotch removal
    public var sharpenAmount: Float        // 0.0 ... 1.2 halo-free unsharp amount
    public var sharpenThreshold: Float     // 0.004 ... 0.035 noise coring threshold
    public var wbCoolBias: Float           // -0.2 ... +0.25 Pixel neutral-cool AWB bias
    public var saturation: Float           // 0.7 ... 1.35 global saturation
    public var vibrance: Float             // 0.0 ... 0.40 smart sky/foliage vibrance
    public var realToneStrength: Float     // 0.0 ... 1.0 skin hue & melanin preservation
    public var grainAmount: Float          // 0.0 ... 0.025 organic photographic grain
    public var superResSharpness: Float    // 0.5 ... 2.0 Sabre / Super Res kernel tightness
    public var ultraHDRHeadroom: Float     // 1.0 ... 3.5 Ultra HDR linear stops

    public init(
        frameCount: Int,
        highlightProtectEV: Float,
        localToneStrength: Float,
        shadowLiftGain: Float,
        blackPoint: Float,
        sCurveStrength: Float,
        microContrast: Float,
        lumaDenoise: Float,
        chromaDenoise: Float,
        sharpenAmount: Float,
        sharpenThreshold: Float,
        wbCoolBias: Float,
        saturation: Float,
        vibrance: Float,
        realToneStrength: Float,
        grainAmount: Float,
        superResSharpness: Float,
        ultraHDRHeadroom: Float
    ) {
        self.frameCount = frameCount
        self.highlightProtectEV = highlightProtectEV
        self.localToneStrength = localToneStrength
        self.shadowLiftGain = shadowLiftGain
        self.blackPoint = blackPoint
        self.sCurveStrength = sCurveStrength
        self.microContrast = microContrast
        self.lumaDenoise = lumaDenoise
        self.chromaDenoise = chromaDenoise
        self.sharpenAmount = sharpenAmount
        self.sharpenThreshold = sharpenThreshold
        self.wbCoolBias = wbCoolBias
        self.saturation = saturation
        self.vibrance = vibrance
        self.realToneStrength = realToneStrength
        self.grainAmount = grainAmount
        self.superResSharpness = superResSharpness
        self.ultraHDRHeadroom = ultraHDRHeadroom
    }
}

// MARK: - Exportable Config Bundle (PixelCam .pixelcfg JSON)

public struct PixelCamExportConfig: Codable, Equatable, Sendable {
    public var configVersion: Int = 2
    public var profileName: String
    public var baseProfile: PixelLookProfile
    public var hdrPlusMode: HDRPlusMode
    public var ultraHDREnabled: Bool
    public var richColorDisplayP3: Bool
    public var libPatcher: LibPatcherConfig
    public var neuralAI: NeuralEnhancementConfig?
}

// MARK: - Persistent Settings Store

@MainActor
public final class PixelSettingsStore: ObservableObject {
    private static let storageKey = "com.pixelcam.settings.v1"

    // Quick Settings (General)
    @Published public var autoNightSight: AutoNightSightOption = .auto { didSet { persist() } }
    @Published public var flash: FlashOption = .off { didSet { persist() } }
    @Published public var timer: TimerOption = .off { didSet { persist() } }
    @Published public var topShot: TopShotOption = .auto { didSet { persist() } }
    @Published public var aspectRatio: AspectRatioOption = .full4x3 { didSet { persist() } }
    @Published public var macroFocus: MacroFocusOption = .auto { didSet { persist() } }

    // Quick Settings (Pro)
    @Published public var resolution: ResolutionOption = .mp12 { didSet { persist() } }
    @Published public var rawOutput: RawOutputOption = .processedOnly { didSet { persist() } }
    @Published public var lensSelection: LensSelectionOption = .auto { didSet { persist() } }

    // Pixel Camera General Settings
    @Published public var saveLocation: Bool = true { didSet { persist() } }
    @Published public var cameraSounds: Bool = true { didSet { persist() } }
    @Published public var showFramingHints: Bool = true { didSet { persist() } }
    @Published public var gridType: GridTypeOption = .threeByThree { didSet { persist() } }
    @Published public var mirrorFrontCamera: Bool = true { didSet { persist() } }
    @Published public var timerLightAndHaptics: Bool = true { didSet { persist() } }
    @Published public var volumeKeyAction: VolumeKeyAction = .shutter { didSet { persist() } }
    @Published public var doubleTapAction: DoubleTapAction = .zoom { didSet { persist() } }

    // Pixel Advanced / Photo Settings
    @Published public var richColorP3: Bool = true { didSet { persist() } }
    @Published public var ultraHDREnabled: Bool = true { didSet { persist() } }
    @Published public var saveHEIF: Bool = true { didSet { persist() } }
    @Published public var enableAstrophotography: Bool = true { didSet { persist() } }
    @Published public var superResZoomEnabled: Bool = true { didSet { persist() } }

    // On-Device Pixel Neural AI Post-Enhancement (ANE + MPSGraph PixelDetailNet)
    @Published public var neuralAI: NeuralEnhancementConfig = NeuralEnhancementConfig() { didSet { persist() } }

    // Pro Overlays ("Better than GCam")
    @Published public var enableProControls: Bool = true { didSet { persist() } }
    @Published public var showLiveHistogram: Bool = false { didSet { persist() } }
    @Published public var showFocusPeaking: Bool = false { didSet { persist() } }
    @Published public var showExposureZebras: Bool = false { didSet { persist() } }

    // Pixel Computational Engine & LibPatcher
    @Published public var hdrPlusMode: HDRPlusMode = .hdrPlusEnhanced { didSet { persist() } }
    @Published public var lookProfile: PixelLookProfile = .pixel9Modern {
        didSet {
            if lookProfile != .custom && !isLoading {
                libPatcher = lookProfile.defaultTuning
            }
            persist()
        }
    }
    @Published public var libPatcher: LibPatcherConfig = PixelLookProfile.pixel9Modern.defaultTuning {
        didSet {
            if !isLoading && lookProfile != .custom && libPatcher != lookProfile.defaultTuning {
                lookProfile = .custom
            }
            persist()
        }
    }

    private var isLoading = false

    public init() {
        load()
    }

    public func applyProfile(_ profile: PixelLookProfile) {
        isLoading = true
        lookProfile = profile
        if profile != .custom {
            libPatcher = profile.defaultTuning
        }
        isLoading = false
        persist()
    }

    public func resetAllSettings() {
        isLoading = true
        autoNightSight = .auto
        flash = .off
        timer = .off
        topShot = .auto
        aspectRatio = .full4x3
        macroFocus = .auto
        resolution = .mp12
        rawOutput = .processedOnly
        lensSelection = .auto
        saveLocation = true
        cameraSounds = true
        showFramingHints = true
        gridType = .threeByThree
        mirrorFrontCamera = true
        timerLightAndHaptics = true
        volumeKeyAction = .shutter
        doubleTapAction = .zoom
        richColorP3 = true
        ultraHDREnabled = true
        saveHEIF = true
        enableAstrophotography = true
        superResZoomEnabled = true
        enableProControls = true
        showLiveHistogram = false
        showFocusPeaking = false
        showExposureZebras = false
        hdrPlusMode = .hdrPlusEnhanced
        lookProfile = .pixel9Modern
        libPatcher = PixelLookProfile.pixel9Modern.defaultTuning
        neuralAI = NeuralEnhancementConfig()
        isLoading = false
        persist()
    }

    // MARK: - Export / Import Shareable Config

    public func exportConfigJSON(name: String = "My PixelCam Profile") throws -> Data {
        let bundle = PixelCamExportConfig(
            profileName: name,
            baseProfile: lookProfile,
            hdrPlusMode: hdrPlusMode,
            ultraHDREnabled: ultraHDREnabled,
            richColorDisplayP3: richColorP3,
            libPatcher: libPatcher,
            neuralAI: neuralAI
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(bundle)
    }

    public func importConfigJSON(_ data: Data) throws -> PixelCamExportConfig {
        let decoded = try JSONDecoder().decode(PixelCamExportConfig.self, from: data)
        isLoading = true
        hdrPlusMode = decoded.hdrPlusMode
        ultraHDREnabled = decoded.ultraHDREnabled
        richColorP3 = decoded.richColorDisplayP3
        libPatcher = decoded.libPatcher
        if let ai = decoded.neuralAI {
            neuralAI = ai
        }
        lookProfile = decoded.baseProfile == .custom ? .custom : decoded.baseProfile
        isLoading = false
        persist()
        return decoded
    }

    // MARK: - Persistence

    private struct Snapshot: Codable {
        var autoNightSight: AutoNightSightOption
        var flash: FlashOption
        var timer: TimerOption
        var topShot: TopShotOption
        var aspectRatio: AspectRatioOption
        var macroFocus: MacroFocusOption
        var resolution: ResolutionOption
        var rawOutput: RawOutputOption
        var lensSelection: LensSelectionOption
        var saveLocation: Bool
        var cameraSounds: Bool
        var showFramingHints: Bool
        var gridType: GridTypeOption
        var mirrorFrontCamera: Bool
        var timerLightAndHaptics: Bool
        var volumeKeyAction: VolumeKeyAction
        var doubleTapAction: DoubleTapAction
        var richColorP3: Bool
        var ultraHDREnabled: Bool
        var saveHEIF: Bool
        var enableAstrophotography: Bool
        var superResZoomEnabled: Bool
        var enableProControls: Bool
        var showLiveHistogram: Bool
        var showFocusPeaking: Bool
        var showExposureZebras: Bool
        var hdrPlusMode: HDRPlusMode
        var lookProfile: PixelLookProfile
        var libPatcher: LibPatcherConfig
        var neuralAI: NeuralEnhancementConfig?
    }

    private func persist() {
        guard !isLoading else { return }
        let snap = Snapshot(
            autoNightSight: autoNightSight,
            flash: flash,
            timer: timer,
            topShot: topShot,
            aspectRatio: aspectRatio,
            macroFocus: macroFocus,
            resolution: resolution,
            rawOutput: rawOutput,
            lensSelection: lensSelection,
            saveLocation: saveLocation,
            cameraSounds: cameraSounds,
            showFramingHints: showFramingHints,
            gridType: gridType,
            mirrorFrontCamera: mirrorFrontCamera,
            timerLightAndHaptics: timerLightAndHaptics,
            volumeKeyAction: volumeKeyAction,
            doubleTapAction: doubleTapAction,
            richColorP3: richColorP3,
            ultraHDREnabled: ultraHDREnabled,
            saveHEIF: saveHEIF,
            enableAstrophotography: enableAstrophotography,
            superResZoomEnabled: superResZoomEnabled,
            enableProControls: enableProControls,
            showLiveHistogram: showLiveHistogram,
            showFocusPeaking: showFocusPeaking,
            showExposureZebras: showExposureZebras,
            hdrPlusMode: hdrPlusMode,
            lookProfile: lookProfile,
            libPatcher: libPatcher,
            neuralAI: neuralAI
        )
        if let data = try? JSONEncoder().encode(snap) {
            UserDefaults.standard.set(data, forKey: Self.storageKey)
        }
    }

    private func load() {
        guard let data = UserDefaults.standard.data(forKey: Self.storageKey),
              let snap = try? JSONDecoder().decode(Snapshot.self, from: data) else {
            return
        }
        isLoading = true
        autoNightSight = snap.autoNightSight
        flash = snap.flash
        timer = snap.timer
        topShot = snap.topShot
        aspectRatio = snap.aspectRatio
        macroFocus = snap.macroFocus
        resolution = snap.resolution
        rawOutput = snap.rawOutput
        lensSelection = snap.lensSelection
        saveLocation = snap.saveLocation
        cameraSounds = snap.cameraSounds
        showFramingHints = snap.showFramingHints
        gridType = snap.gridType
        mirrorFrontCamera = snap.mirrorFrontCamera
        timerLightAndHaptics = snap.timerLightAndHaptics
        volumeKeyAction = snap.volumeKeyAction
        doubleTapAction = snap.doubleTapAction
        richColorP3 = snap.richColorP3
        ultraHDREnabled = snap.ultraHDREnabled
        saveHEIF = snap.saveHEIF
        enableAstrophotography = snap.enableAstrophotography
        superResZoomEnabled = snap.superResZoomEnabled
        enableProControls = snap.enableProControls
        showLiveHistogram = snap.showLiveHistogram
        showFocusPeaking = snap.showFocusPeaking
        showExposureZebras = snap.showExposureZebras
        hdrPlusMode = snap.hdrPlusMode
        lookProfile = snap.lookProfile
        libPatcher = snap.libPatcher
        neuralAI = snap.neuralAI ?? NeuralEnhancementConfig()
        isLoading = false
    }
}
