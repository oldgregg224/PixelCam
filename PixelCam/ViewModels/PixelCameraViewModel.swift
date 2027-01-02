//
//  PixelCameraViewModel.swift
//  PixelCam
//
//  Central reactive coordinator connecting AVFoundation RAW capture, Metal HDR+
//  & PixelToneMapper engines, CoreMotion leveler, CoreLocation, and Pixel UI state.
//

import AVFoundation
import Combine
import CoreLocation
import Foundation
import Metal
import SwiftUI
import UIKit

@MainActor
public final class PixelCameraViewModel: NSObject, ObservableObject {
    // MARK: - Core Dependencies
    public let settings = PixelSettingsStore()
    public let motionManager = MotionAndFramingManager()
    public let capabilities: CameraCapabilities

    private let captureEngine = RawCaptureEngine()
    private let metalContext = MetalContext.shared
    private let hdrPipeline: HDRPlusPipeline?
    private let toneMapper: PixelToneMapper?
    private let portraitEngine: PortraitDepthEngine?
    private let motionEngine: MotionModeEngine?
    private let neuralEnhancer: PixelNeuralEnhancer?
    private let photoSaver: PhotoOutputSaver?
    private let locationManager = CLLocationManager()

    // Thread-safe live Metal preview bridge (receives frames directly on videoOutputQueue)
    private let rendererBox = PreviewRendererBox()

    public func attachPreviewRenderer(_ renderer: MetalViewfinderRenderer) {
        rendererBox.set(renderer)
        syncLivePreviewParams()
    }

    // MARK: - Camera & Mode State
    @Published public var captureCategory: CaptureCategory = .photo
    @Published public var activeMode: CameraMode = .photo
    @Published public var isFrontCamera: Bool = false
    @Published public var activeLens: LensOption
    @Published public var displayZoomFactor: CGFloat = 1.0
    @Published public var showZoomRuler: Bool = false

    // MARK: - Pixel On-Viewfinder Sliders & Pro Controls
    @Published public var brightnessSliderEV: Float = 0.0        // -2.0 ... +2.0 EV
    @Published public var shadowsSlider: Float = 0.0             // -1.0 ... +1.0
    @Published public var whiteBalanceSlider: Float = 0.0        // -1.0 (cool) ... +1.0 (warm)
    @Published public var manualFocusPosition: Float? = nil      // nil = AF, 0.0...1.0 = MF
    @Published public var manualISO: Float? = nil                // nil = Auto
    @Published public var manualShutterSeconds: Double? = nil    // nil = Auto
    @Published public var isAEAFSelected: Bool = false
    @Published public var isAEAFLocked: Bool = false
    @Published public var focusReticlePoint: CGPoint? = nil
    @Published public var showViewfinderSliders: Bool = false
    @Published public var showProControlsBar: Bool = false
    @Published public var activeProTool: ProControlTool = .brightness
    @Published public var portraitFStop: Float = 2.0             // f/1.4 ... f/8.0

    // MARK: - Sheets & Navigation
    @Published public var showQuickSettings: Bool = false
    @Published public var quickSettingsTab: Int = 0              // 0 = General, 1 = Pro
    @Published public var showFullSettings: Bool = false
    @Published public var showPhotoReviewer: Bool = false

    // MARK: - Live Telemetry & Capture State
    @Published public var currentISO: Float = 100
    @Published public var currentExposureDuration: Double = 1.0 / 60.0
    @Published public var liveHistogram: LiveHistogramData = .empty
    @Published public var isCapturing: Bool = false
    @Published public var captureProgress: Double = 0.0
    @Published public var captureStatusBanner: String? = nil
    @Published public var countdownRemaining: Int = 0
    @Published public var isRecordingVideo: Bool = false
    @Published public var videoElapsedSeconds: Int = 0
    @Published public var shutterFlashOpacity: Double = 0.0
    @Published public var customAIModelName: String? = nil

    // MARK: - Gallery / Last Capture & Non-Destructive Linear Cache
    @Published public var capturedGallery: [CapturedPhotoItem] = []
    @Published public var selectedReviewItem: CapturedPhotoItem? = nil
    @Published public var permissionDeniedMessage: String? = nil

    private var cachedLinearTextures: [String: (texture: MTLTexture, exifOrientation: Int32)] = [:]
    private var videoTimer: Timer?
    private var focusHideTask: Task<Void, Never>?
    private var lastLocation: CLLocation?

    // MARK: - Computed Pixel Indicators

    public var isLowLightAutoNightSightActive: Bool {
        activeMode == .photo &&
        settings.autoNightSight == .auto &&
        currentISO >= 800
    }

    public var isAstrophotographyReady: Bool {
        activeMode == .nightSight &&
        settings.enableAstrophotography &&
        motionManager.isTripodStable &&
        currentISO >= 400
    }

    public var isSuperResZoomActive: Bool {
        settings.superResZoomEnabled && displayZoomFactor >= 1.5
    }

    public var hasModifiedControls: Bool {
        abs(brightnessSliderEV) > 0.02 ||
        abs(shadowsSlider) > 0.02 ||
        abs(whiteBalanceSlider) > 0.02 ||
        manualFocusPosition != nil ||
        manualISO != nil ||
        manualShutterSeconds != nil
    }

    // MARK: - Init

    public override init() {
        let caps = CameraCapabilities.detect()
        self.capabilities = caps
        self.activeLens = caps.availableBackLenses.first(where: { $0.zoomFactor == 1.0 })
            ?? LensOption(id: "wide", displayLabel: "1x", zoomFactor: 1.0, physicalDeviceType: .builtInWideAngleCamera)

        if let ctx = metalContext {
            self.hdrPipeline = HDRPlusPipeline(context: ctx)
            self.toneMapper = PixelToneMapper(context: ctx)
            self.portraitEngine = PortraitDepthEngine(context: ctx)
            self.motionEngine = MotionModeEngine(context: ctx)
            self.neuralEnhancer = PixelNeuralEnhancer(context: ctx)
            self.photoSaver = PhotoOutputSaver(ciContext: ctx.ciContext)
        } else {
            self.hdrPipeline = nil
            self.toneMapper = nil
            self.portraitEngine = nil
            self.motionEngine = nil
            self.neuralEnhancer = nil
            self.photoSaver = nil
        }

        super.init()
        captureEngine.delegate = self
        locationManager.delegate = self
        locationManager.desiredAccuracy = kCLLocationAccuracyBest
    }

    public func importCustomCoreMLModel(from url: URL) throws {
        guard let neuralEnhancer else { return }
        let didAccess = url.startAccessingSecurityScopedResource()
        defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
        let name = try neuralEnhancer.loadCustomCoreMLModel(from: url)
        customAIModelName = name
    }

    public func removeCustomCoreMLModel() {
        neuralEnhancer?.clearCustomCoreMLModel()
        customAIModelName = nil
    }

    public var activeNeuralEngineDisplayName: String {
        customAIModelName ?? neuralEnhancer?.activeEngineDisplayName ?? "Built-in PixelDetailNet + ANE"
    }

    // MARK: - Lifecycle

    public func onAppear() {
        motionManager.start()
        if settings.saveLocation {
            locationManager.requestWhenInUseAuthorization()
            locationManager.startUpdatingLocation()
        }
        requestCameraAndStart()
    }

    public func onDisappear() {
        motionManager.stop()
        captureEngine.stopRunning()
        locationManager.stopUpdatingLocation()
    }

    public func handleScenePhaseChange(_ phase: ScenePhase) {
        switch phase {
        case .active:
            motionManager.start()
            captureEngine.startRunning()
        case .background:
            motionManager.stop()
            captureEngine.stopRunning()
        default:
            break
        }
    }

    private func requestCameraAndStart() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startCaptureSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor in
                    if granted {
                        self?.startCaptureSession()
                    } else {
                        self?.permissionDeniedMessage = "Camera access is required for PixelCam. Enable it in iOS Settings > PixelCam."
                    }
                }
            }
        default:
            permissionDeniedMessage = "Camera access is disabled. Enable Camera access in iOS Settings > PixelCam."
        }
    }

    private func startCaptureSession() {
        captureEngine.configureSession(position: .back, lensType: activeLens.physicalDeviceType) { [weak self] result in
            Task { @MainActor in
                switch result {
                case .success:
                    self?.captureEngine.startRunning()
                    self?.syncLivePreviewParams()
                case .failure(let err):
                    self?.permissionDeniedMessage = err.localizedDescription
                }
            }
        }
    }

    // MARK: - Mode & Lens Selection

    public func selectCategory(_ category: CaptureCategory) {
        guard category != captureCategory else { return }
        PixelHaptics.tick()
        captureCategory = category
        activeMode = (category == .photo) ? .photo : .video
    }

    public func selectMode(_ mode: CameraMode) {
        guard mode != activeMode else { return }
        PixelHaptics.tick()
        activeMode = mode
        captureCategory = mode.category
        if mode == .portrait && displayZoomFactor < 1.5 {
            // Pixel Portrait defaults smoothly to ~1.5x or 2x framing
            setZoom(2.0)
        }
    }

    public func selectLens(_ lens: LensOption) {
        PixelHaptics.tick()
        isFrontCamera = false
        activeLens = lens
        displayZoomFactor = lens.zoomFactor
        let digitalFactor: CGFloat = lens.isInSensorCrop ? 2.0 : 1.0
        captureEngine.selectLens(position: .back, deviceType: lens.physicalDeviceType, digitalZoom: digitalFactor)
    }

    public func setZoom(_ newDisplayZoom: CGFloat) {
        let minZ: CGFloat = capabilities.availableBackLenses.first?.zoomFactor ?? 1.0
        let clamped = min(max(newDisplayZoom, minZ), capabilities.maxSuperResZoom)
        displayZoomFactor = clamped

        if settings.lensSelection == .auto && !isFrontCamera {
            // Automatically switch to best physical optical lens (just like Pixel Camera)
            let bestLens = bestPhysicalLens(for: clamped)
            if bestLens.id != activeLens.id {
                activeLens = bestLens
                let relZoom = max(clamped / max(bestLens.zoomFactor, 0.5), 1.0)
                captureEngine.selectLens(
                    position: .back,
                    deviceType: bestLens.physicalDeviceType,
                    digitalZoom: bestLens.isInSensorCrop ? clamped : relZoom
                )
                return
            }
        }

        let baseFactor = activeLens.isInSensorCrop ? 1.0 : activeLens.zoomFactor
        let relZoom = max(clamped / max(baseFactor, 0.5), 1.0)
        captureEngine.setZoomFactor(relZoom)
    }

    private func bestPhysicalLens(for zoom: CGFloat) -> LensOption {
        let physicals = capabilities.availableBackLenses.filter { !$0.isInSensorCrop }
        var chosen = physicals.first ?? activeLens
        for lens in physicals where zoom >= lens.zoomFactor - 0.05 {
            chosen = lens
        }
        return chosen
    }

    public func toggleFrontBackCamera() {
        PixelHaptics.softImpact()
        isFrontCamera.toggle()
        if isFrontCamera {
            displayZoomFactor = 1.0
            captureEngine.selectLens(position: .front, deviceType: .builtInWideAngleCamera, digitalZoom: 1.0)
        } else {
            selectLens(activeLens)
        }
    }

    // MARK: - Focus, Dual Exposure / Shadows / WB & Pro Manual Controls

    public func handleTapToFocus(normalizedPoint: CGPoint) {
        PixelHaptics.tick()
        focusReticlePoint = normalizedPoint
        isAEAFSelected = true
        isAEAFLocked = false
        showViewfinderSliders = true
        manualFocusPosition = nil
        captureEngine.focusAndExpose(at: normalizedPoint, lock: false)

        focusHideTask?.cancel()
        focusHideTask = Task {
            try? await Task.sleep(nanoseconds: 5_500_000_000)
            if !Task.isCancelled && !isAEAFLocked {
                focusReticlePoint = nil
            }
        }
    }

    public func toggleAEAFLock() {
        PixelHaptics.tick()
        isAEAFLocked.toggle()
        let pt = focusReticlePoint ?? CGPoint(x: 0.5, y: 0.5)
        captureEngine.focusAndExpose(at: pt, lock: isAEAFLocked)
    }

    public func updateBrightnessSlider(_ ev: Float) {
        brightnessSliderEV = min(max(ev, -2.0), 2.0)
        captureEngine.setExposureBias(brightnessSliderEV * 0.75)
        syncLivePreviewParams()
    }

    public func updateShadowsSlider(_ val: Float) {
        shadowsSlider = min(max(val, -1.0), 1.0)
        syncLivePreviewParams()
    }

    public func updateWhiteBalanceSlider(_ val: Float) {
        whiteBalanceSlider = min(max(val, -1.0), 1.0)
        // Map -1...1 to ~3200K (cool) ... 7600K (warm)
        if abs(whiteBalanceSlider) < 0.03 {
            captureEngine.setManualWhiteBalance(kelvin: nil)
        } else {
            let kelvin = 5200.0 + whiteBalanceSlider * 2200.0
            captureEngine.setManualWhiteBalance(kelvin: kelvin)
        }
        syncLivePreviewParams()
    }

    public func updateManualFocus(_ pos: Float?) {
        manualFocusPosition = pos
        captureEngine.setManualFocus(lensPosition: pos)
        syncLivePreviewParams()
    }

    public func updateManualISO(_ iso: Float?) {
        manualISO = iso
        captureEngine.setManualExposure(iso: iso, shutterSeconds: manualShutterSeconds)
    }

    public func updateManualShutter(_ seconds: Double?) {
        manualShutterSeconds = seconds
        captureEngine.setManualExposure(iso: manualISO, shutterSeconds: seconds)
    }

    public func resetManualControls() {
        PixelHaptics.tick()
        brightnessSliderEV = 0.0
        shadowsSlider = 0.0
        whiteBalanceSlider = 0.0
        manualFocusPosition = nil
        manualISO = nil
        manualShutterSeconds = nil
        isAEAFLocked = false
        captureEngine.setExposureBias(0)
        captureEngine.setManualFocus(lensPosition: nil)
        captureEngine.setManualExposure(iso: nil, shutterSeconds: nil)
        captureEngine.setManualWhiteBalance(kelvin: nil)
        syncLivePreviewParams()
    }

    public func syncLivePreviewParams() {
        let tuning = settings.libPatcher
        let showPeaking = settings.showFocusPeaking || (manualFocusPosition != nil)
        rendererBox.get()?.updateParams(ViewfinderPreviewParams(
            exposureBias: brightnessSliderEV,
            shadowAdjust: shadowsSlider,
            whiteBalanceTemp: whiteBalanceSlider - tuning.wbCoolBias * 0.5,
            whiteBalanceTint: 0.0,
            contrastBoost: tuning.sCurveStrength,
            saturationBoost: tuning.saturation,
            showFocusPeaking: showPeaking ? 1 : 0,
            showZebras: settings.showExposureZebras ? 1 : 0,
            peakingColorAndTime: SIMD4<Float>(0.99, 0.84, 0.39, 0.0)
        ))
    }

    // MARK: - Primary Shutter Trigger

    public func triggerShutter() {
        if captureCategory == .video {
            toggleVideoRecording()
            return
        }
        guard !isCapturing else { return }

        if settings.timer != .off {
            runCountdownAndCapture(seconds: settings.timer.rawValue)
        } else {
            executeComputationalPhotoCapture()
        }
    }

    private func runCountdownAndCapture(seconds: Int) {
        isCapturing = true
        countdownRemaining = seconds
        Task {
            for remaining in stride(from: seconds, through: 1, by: -1) {
                countdownRemaining = remaining
                if settings.timerLightAndHaptics { PixelHaptics.softImpact() }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
            countdownRemaining = 0
            isCapturing = false
            executeComputationalPhotoCapture()
        }
    }

    private func executeComputationalPhotoCapture() {
        guard let hdrPipeline, let toneMapper, let photoSaver else { return }

        PixelHaptics.shutterTap()
        isCapturing = true
        captureProgress = 0.05

        // Subtle Pixel shutter flash animation
        withAnimation(.easeOut(duration: 0.08)) { shutterFlashOpacity = 0.65 }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.09) {
            withAnimation(.easeOut(duration: 0.18)) { self.shutterFlashOpacity = 0.0 }
        }

        let effectiveMode: CameraMode = isLowLightAutoNightSightActive ? .nightSight : activeMode
        let tuning = settings.libPatcher
        let profile = settings.lookProfile
        let hdrMode = settings.hdrPlusMode
        let useP3 = settings.richColorP3
        let useUltraHDR = settings.ultraHDREnabled
        let saveHEIF = settings.saveHEIF
        let saveRaw = settings.rawOutput == .rawPlusJpeg
        let zoom = displayZoomFactor
        let superResOn = settings.superResZoomEnabled
        let brightnessEV = brightnessSliderEV
        let shadowAdj = shadowsSlider
        let wbShift = whiteBalanceSlider
        let aperture = portraitFStop
        let captureLocation = settings.saveLocation ? lastLocation : nil
        let neuralConfig = settings.neuralAI
        let neuralEnhancerRef = self.neuralEnhancer
        let captureAngle = motionManager.captureRotationAngle
        let backRawFallbackOrient = motionManager.backRawExifOrientation
        let isFront = isFrontCamera
        let mirrorFront = settings.mirrorFrontCamera
        // VideoDataOutput frames are already rotated to 90° portrait; compute delta for landscape / mirror
        let zslExifOrientation: Int32 = {
            if isFront && !mirrorFront {
                switch Int(captureAngle) {
                case 0:   return 5
                case 180: return 7
                case 270: return 4
                default:  return 2 // un-mirror portrait selfie
                }
            }
            switch Int(captureAngle) {
            case 0:   return 8 // phone turned landscape-left
            case 180: return 6 // phone turned landscape-right
            case 270: return 3 // upside-down
            default:  return 1 // upright portrait
            }
        }()
        let captureISO = currentISO
        let startTime = Date()

        let plan = BurstCapturePlan.plan(
            mode: effectiveMode,
            hdrPlusMode: hdrMode,
            tuning: tuning,
            currentISO: captureISO,
            isTripodStable: motionManager.isTripodStable,
            astroEnabled: settings.enableAstrophotography
        )

        if effectiveMode == .nightSight {
            captureStatusBanner = plan.isAstrophotography
                ? "Astrophotography active — keep phone completely still"
                : "Night Sight — hold steady while capturing"
        } else if effectiveMode == .longExposure {
            captureStatusBanner = "Long Exposure — hold steady"
        } else if hdrMode == .hdrPlusEnhanced {
            captureStatusBanner = "HDR+ Enhanced — capturing \(plan.frameCount) RAW frames"
        }

        // Branch 1: Long Exposure Mode
        if effectiveMode == .longExposure, let motionEngine {
            captureEngine.captureLongExposureFrames(count: 24) { [weak self] frames in
                Task.detached(priority: .userInitiated) {
                    do {
                        let stacked = try motionEngine.renderLongExposure(frames: frames)
                        let output = try toneMapper.renderPixelLook(
                            linearHDRTexture: stacked,
                            tuning: tuning,
                            brightnessSliderEV: brightnessEV,
                            shadowSlider: shadowAdj,
                            useDisplayP3: useP3,
                            generateUltraHDRGainMap: useUltraHDR,
                            exifOrientation: zslExifOrientation
                        )
                        let neuralResult = try? neuralEnhancerRef?.enhance(
                            baseSDRTexture: output.sdrTexture,
                            baseSDRImage: output.sdrCGImage,
                            config: neuralConfig,
                            useDisplayP3: useP3,
                            iso: captureISO
                        )
                        await self?.finalizeCapturedOutput(
                            output: output,
                            neuralResult: neuralResult,
                            linearTexture: stacked,
                            linearExifOrientation: zslExifOrientation,
                            rawDNGData: nil,
                            mode: effectiveMode,
                            profile: profile,
                            hdrMode: hdrMode,
                            frameCount: frames.count,
                            superRes: false,
                            astro: false,
                            snrBoost: 10.0 * log10(Float(frames.count)),
                            startTime: startTime,
                            saveHEIF: saveHEIF,
                            useP3: useP3,
                            useUltraHDR: useUltraHDR,
                            location: captureLocation,
                            saver: photoSaver
                        )
                    } catch {
                        await self?.handleCaptureFailure(error)
                    }
                }
            }
            return
        }

        // Branch 2: Zero-Shutter-Lag HDR+ Fast Burst (when HDR+ ZSL is selected in Photo mode)
        if effectiveMode == .photo && hdrMode == .hdrPlusZSL && !saveRaw {
            let zslFrames = captureEngine.zslBuffer.snapshotBurst(maxFrames: min(tuning.frameCount, 6))
            if !zslFrames.isEmpty {
                Task.detached(priority: .userInitiated) { [weak self] in
                    do {
                        let merged = try hdrPipeline.processZSLBurst(
                            frames: zslFrames,
                            tuning: tuning,
                            whiteBalanceTempShift: wbShift,
                            whiteBalanceTintShift: 0
                        )
                        let output = try toneMapper.renderPixelLook(
                            linearHDRTexture: merged.linearRGBTexture,
                            tuning: tuning,
                            brightnessSliderEV: brightnessEV,
                            shadowSlider: shadowAdj,
                            useDisplayP3: useP3,
                            generateUltraHDRGainMap: useUltraHDR,
                            exifOrientation: zslExifOrientation
                        )
                        let neuralResult = try? neuralEnhancerRef?.enhance(
                            baseSDRTexture: output.sdrTexture,
                            baseSDRImage: output.sdrCGImage,
                            config: neuralConfig,
                            useDisplayP3: useP3,
                            iso: captureISO
                        )
                        await self?.finalizeCapturedOutput(
                            output: output,
                            neuralResult: neuralResult,
                            linearTexture: merged.linearRGBTexture,
                            linearExifOrientation: zslExifOrientation,
                            rawDNGData: nil,
                            mode: effectiveMode,
                            profile: profile,
                            hdrMode: hdrMode,
                            frameCount: merged.mergedFrameCount,
                            superRes: false,
                            astro: false,
                            snrBoost: merged.estimatedSNRBoostDB,
                            startTime: startTime,
                            saveHEIF: saveHEIF,
                            useP3: useP3,
                            useUltraHDR: useUltraHDR,
                            location: captureLocation,
                            saver: photoSaver
                        )
                    } catch {
                        await self?.handleCaptureFailure(error)
                    }
                }
                return
            }
        }

        // Branch 3: Full 14-Bit Bayer RAW Multi-Frame HDR+ Enhanced / Night Sight / Portrait / Action Pan
        let portraitEngineRef = self.portraitEngine
        let motionEngineRef = self.motionEngine
        let zslBufferRef = self.captureEngine.zslBuffer

        captureEngine.captureRawBurst(
            plan: plan,
            resolution: settings.resolution,
            enableDepthAndMatte: effectiveMode == .portrait,
            flash: settings.flash,
            rotationAngle: captureAngle,
            fallbackExifOrientation: backRawFallbackOrient,
            progressHandler: { [weak self] prog in
                Task { @MainActor in self?.captureProgress = prog }
            },
            completion: { [weak self] result in
                Task.detached(priority: .userInitiated) {
                    do {
                        let merged: HDRPlusMergeResult
                        var dngToSave: Data? = nil
                        var depthData: AVDepthData? = nil
                        var matte: AVPortraitEffectsMatte? = nil
                        var resolvedOrientation: Int32 = backRawFallbackOrient

                        switch result {
                        case .success(let rawFrames):
                            dngToSave = saveRaw ? rawFrames.first?.rawDNGData : nil
                            depthData = rawFrames.first?.depthData
                            matte = rawFrames.first?.portraitMatte
                            resolvedOrientation = rawFrames.first?.exifOrientation ?? backRawFallbackOrient
                            merged = try hdrPipeline.processRawBurst(
                                frames: rawFrames,
                                tuning: tuning,
                                zoomFactor: zoom,
                                superResEnabled: superResOn,
                                whiteBalanceTempShift: wbShift,
                                whiteBalanceTintShift: 0,
                                progressHandler: { p in
                                    Task { @MainActor in self?.captureProgress = 0.5 + p * 0.40 }
                                }
                            )
                        case .failure:
                            resolvedOrientation = zslExifOrientation
                            let fallbackFrames = zslBufferRef.snapshotBurst(maxFrames: 6)
                            merged = try hdrPipeline.processZSLBurst(
                                frames: fallbackFrames,
                                tuning: tuning,
                                whiteBalanceTempShift: wbShift,
                                whiteBalanceTintShift: 0
                            )
                        }

                        var finalLinear = merged.linearRGBTexture

                        // Apply Mode-Specific Computational Post-Pass
                        if effectiveMode == .portrait, let portraitEngineRef {
                            finalLinear = try portraitEngineRef.applyOpticalBokeh(
                                colorTexture: finalLinear,
                                depthData: depthData,
                                portraitMatte: matte,
                                apertureFStop: aperture
                            )
                        } else if effectiveMode == .actionPan, let motionEngineRef {
                            finalLinear = try motionEngineRef.renderActionPan(colorTexture: finalLinear)
                        }

                        // Pixel Multi-Scale Laplacian Tone Map + S-Curve + Ultra HDR Gain Map (Upright!)
                        let output = try toneMapper.renderPixelLook(
                            linearHDRTexture: finalLinear,
                            tuning: tuning,
                            brightnessSliderEV: brightnessEV,
                            shadowSlider: shadowAdj,
                            useDisplayP3: useP3,
                            generateUltraHDRGainMap: useUltraHDR,
                            exifOrientation: resolvedOrientation
                        )

                        // Post-Capture Small On-Device AI Enhancement (runs on upright photo!)
                        if neuralConfig.enabled {
                            await MainActor.run {
                                self?.captureProgress = 0.94
                                self?.captureStatusBanner = "Enhancing with NAFNet + Apple ANE..."
                            }
                        }
                        let neuralResult = try? neuralEnhancerRef?.enhance(
                            baseSDRTexture: output.sdrTexture,
                            baseSDRImage: output.sdrCGImage,
                            config: neuralConfig,
                            useDisplayP3: useP3,
                            iso: captureISO
                        )

                        await self?.finalizeCapturedOutput(
                            output: output,
                            neuralResult: neuralResult,
                            linearTexture: finalLinear,
                            linearExifOrientation: resolvedOrientation,
                            rawDNGData: dngToSave,
                            mode: effectiveMode,
                            profile: profile,
                            hdrMode: hdrMode,
                            frameCount: merged.mergedFrameCount,
                            superRes: merged.usedSuperRes,
                            astro: plan.isAstrophotography,
                            snrBoost: merged.estimatedSNRBoostDB,
                            startTime: startTime,
                            saveHEIF: saveHEIF,
                            useP3: useP3,
                            useUltraHDR: useUltraHDR,
                            location: captureLocation,
                            saver: photoSaver
                        )
                    } catch {
                        await self?.handleCaptureFailure(error)
                    }
                }
            }
        )
    }

    private func finalizeCapturedOutput(
        output: ToneMappedOutput,
        neuralResult: NeuralEnhanceResult?,
        linearTexture: MTLTexture,
        linearExifOrientation: Int32,
        rawDNGData: Data?,
        mode: CameraMode,
        profile: PixelLookProfile,
        hdrMode: HDRPlusMode,
        frameCount: Int,
        superRes: Bool,
        astro: Bool,
        snrBoost: Float,
        startTime: Date,
        saveHEIF: Bool,
        useP3: Bool,
        useUltraHDR: Bool,
        location: CLLocation?,
        saver: PhotoOutputSaver
    ) async {
        let finalCGImage = neuralResult?.enhancedCGImage ?? output.sdrCGImage
        let report = neuralResult?.report ?? .disabled

        let elapsedMs = Int(Date().timeIntervalSince(startTime) * 1000)
        let focalMM = Int(round(24.0 * Double(displayZoomFactor)))
        let telemetry = CaptureTelemetry(
            mode: mode,
            profileUsed: profile,
            hdrPlusMode: hdrMode,
            mergedFrameCount: frameCount,
            superResActive: superRes,
            ultraHDRActive: useUltraHDR && output.gainMapCGImage != nil,
            rawSaved: rawDNGData != nil,
            iso: currentISO,
            exposureDurationSeconds: currentExposureDuration,
            focalLengthEquivalentMM: focalMM,
            apertureFNumber: mode == .portrait ? portraitFStop : 1.78,
            width: finalCGImage.width,
            height: finalCGImage.height,
            processingTimeMs: elapsedMs,
            estimatedSNRBoostDB: snrBoost,
            astrophotographyTriggered: astro,
            neuralReport: report
        )

        let assetID = try? await saver.savePhoto(
            sdrImage: finalCGImage,
            hdrGainMap: output.gainMapCGImage,
            rawDNGData: rawDNGData,
            saveHEIF: saveHEIF,
            useDisplayP3: useP3,
            location: location,
            telemetry: telemetry
        )

        let cacheKey = UUID().uuidString
        // Keep up to 3 recent linear textures in GPU cache for instant profile & AI re-rendering in Reviewer!
        if cachedLinearTextures.count >= 3, let firstKey = cachedLinearTextures.keys.first {
            cachedLinearTextures.removeValue(forKey: firstKey)
        }
        cachedLinearTextures[cacheKey] = (texture: linearTexture, exifOrientation: linearExifOrientation)

        let afterImg = UIImage(cgImage: finalCGImage)
        let beforeImg = report.wasApplied ? UIImage(cgImage: output.sdrCGImage) : nil
        let item = CapturedPhotoItem(
            previewImage: afterImg,
            beforeAIImage: beforeImg,
            fullSizeSDRImage: finalCGImage,
            hdrGainMap: output.gainMapCGImage,
            rawLinearTextureKey: cacheKey,
            metadata: telemetry,
            localAssetIdentifier: assetID
        )

        capturedGallery.insert(item, at: 0)
        selectedReviewItem = item
        captureProgress = 1.0
        isCapturing = false
        captureStatusBanner = nil
        PixelHaptics.captureComplete()
    }

    private func handleCaptureFailure(_ error: Error) {
        isCapturing = false
        captureProgress = 0.0
        captureStatusBanner = error.localizedDescription
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) {
            self.captureStatusBanner = nil
        }
    }

    /// Re-renders a recently captured HDR+ linear RAW texture with any Pixel Look profile & custom AI strength!
    public func rerenderPhoto(
        _ item: CapturedPhotoItem,
        withProfile profile: PixelLookProfile,
        aiEnabled: Bool? = nil,
        aiStrength: Float? = nil
    ) -> (after: UIImage, before: UIImage)? {
        guard let key = item.rawLinearTextureKey,
              let cached = cachedLinearTextures[key],
              let toneMapper else {
            return nil
        }
        let tuning = profile.defaultTuning
        guard let out = try? toneMapper.renderPixelLook(
            linearHDRTexture: cached.texture,
            tuning: tuning,
            brightnessSliderEV: 0,
            shadowSlider: 0,
            useDisplayP3: settings.richColorP3,
            generateUltraHDRGainMap: settings.ultraHDREnabled,
            exifOrientation: cached.exifOrientation
        ) else {
            return nil
        }

        let beforeUI = UIImage(cgImage: out.sdrCGImage)
        var cfg = settings.neuralAI
        if let enabled = aiEnabled { cfg.enabled = enabled }
        if let strength = aiStrength { cfg.strength = strength }

        if cfg.enabled && cfg.strength > 0.01,
           let neuralEnhancer,
           let aiOut = try? neuralEnhancer.enhance(
                baseSDRTexture: out.sdrTexture,
                baseSDRImage: out.sdrCGImage,
                config: cfg,
                useDisplayP3: settings.richColorP3
           ) {
            return (after: UIImage(cgImage: aiOut.enhancedCGImage), before: beforeUI)
        }
        return (after: beforeUI, before: beforeUI)
    }

    // MARK: - Video Recording Controls

    private func toggleVideoRecording() {
        if isRecordingVideo {
            captureEngine.stopVideoRecording()
            isRecordingVideo = false
            videoTimer?.invalidate()
            videoTimer = nil
            PixelHaptics.captureComplete()
        } else {
            PixelHaptics.shutterTap()
            isRecordingVideo = true
            videoElapsedSeconds = 0
            captureEngine.startVideoRecording()
            videoTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
                Task { @MainActor in
                    self?.videoElapsedSeconds += 1
                }
            }
        }
    }
}

// MARK: - RawCaptureEngineDelegate

extension PixelCameraViewModel: RawCaptureEngineDelegate {
    nonisolated public func captureEngine(_ engine: RawCaptureEngine, didOutputPreviewBuffer pixelBuffer: CVPixelBuffer) {
        // Direct thread-safe GPU blit on videoOutputQueue (zero MainActor queue backlog!)
        rendererBox.get()?.updateCameraFrame(pixelBuffer)
    }

    nonisolated public func captureEngine(_ engine: RawCaptureEngine, didUpdateExposureMetrics iso: Float, durationSeconds: Double) {
        Task { @MainActor [weak self] in
            self?.currentISO = iso
            self?.currentExposureDuration = durationSeconds
        }
    }

    nonisolated public func captureEngine(_ engine: RawCaptureEngine, didUpdateHistogram histogram: LiveHistogramData) {
        Task { @MainActor [weak self] in
            self?.liveHistogram = histogram
        }
    }

    nonisolated public func captureEngine(_ engine: RawCaptureEngine, didFinishVideoRecordingTo url: URL, error: Error?) {
        Task { @MainActor [weak self] in
            guard let self else { return }
            if error == nil, let saver = self.photoSaver {
                try? await saver.saveVideo(at: url, location: self.settings.saveLocation ? self.lastLocation : nil)
            }
        }
    }
}

private final class PreviewRendererBox: @unchecked Sendable {
    private let lock = NSLock()
    private weak var renderer: MetalViewfinderRenderer?

    func set(_ r: MetalViewfinderRenderer?) {
        lock.lock()
        renderer = r
        lock.unlock()
    }

    func get() -> MetalViewfinderRenderer? {
        lock.lock()
        let r = renderer
        lock.unlock()
        return r
    }
}

// MARK: - CLLocationManagerDelegate

extension PixelCameraViewModel: CLLocationManagerDelegate {
    nonisolated public func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last else { return }
        Task { @MainActor [weak self] in
            self?.lastLocation = loc
        }
    }
}
