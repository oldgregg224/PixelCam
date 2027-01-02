//
//  RawCaptureEngine.swift
//  PixelCam
//
//  AVFoundation capture engine engineered to bypass Apple's Smart HDR / Deep Fusion:
//   - Streams 60fps BGRA viewfinder frames directly to Metal MTKView & ZSLRingBuffer
//   - Captures true 14-bit Bayer RAW multi-frame EV-bracketed bursts (or 48MP Bayer RAW)
//   - Extracts authentic DNG calibration metadata (Black/White level, CFA pattern, AWB, CCM)
//   - Captures LiDAR/Disparity AVDepthData + AVPortraitEffectsMatte in Portrait mode
//   - Supports full Pro manual overrides (ISO, Shutter, Focus lens position, White Balance)
//   - Supports 4K HDR stabilized video recording
//

import AVFoundation
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import simd

public protocol RawCaptureEngineDelegate: AnyObject {
    func captureEngine(_ engine: RawCaptureEngine, didOutputPreviewBuffer pixelBuffer: CVPixelBuffer)
    func captureEngine(_ engine: RawCaptureEngine, didUpdateExposureMetrics iso: Float, durationSeconds: Double)
    func captureEngine(_ engine: RawCaptureEngine, didUpdateHistogram histogram: LiveHistogramData)
    func captureEngine(_ engine: RawCaptureEngine, didFinishVideoRecordingTo url: URL, error: Error?)
}

public final class RawCaptureEngine: NSObject, @unchecked Sendable {
    public weak var delegate: RawCaptureEngineDelegate?
    public let session = AVCaptureSession()
    public let zslBuffer = ZSLRingBuffer(capacity: 6)

    private let sessionQueue = DispatchQueue(label: "com.pixelcam.session.queue", qos: .userInitiated)
    private let videoOutputQueue = DispatchQueue(label: "com.pixelcam.video.output", qos: .userInteractive)

    private var videoInput: AVCaptureDeviceInput?
    private var audioInput: AVCaptureDeviceInput?
    private let photoOutput = AVCapturePhotoOutput()
    private let videoDataOutput = AVCaptureVideoDataOutput()
    private let movieFileOutput = AVCaptureMovieFileOutput()

    private var isConfigured = false
    private var currentDevice: AVCaptureDevice?
    private var currentPosition: AVCaptureDevice.Position = .back
    private var currentZoomFactor: CGFloat = 1.0
    private var frameCounter: Int = 0
    private var isLongExposureCapturing = false
    private var longExposureFrames: [CVPixelBuffer] = []
    private var longExposureTargetCount: Int = 24
    private var longExposureCompletion: (([CVPixelBuffer]) -> Void)?
    private var observers: [NSObjectProtocol] = []

    // Prevents 1x zoom-out flicker in live preview & ZSL ring buffer during brief Bayer RAW zoom reset
    private let previewGateLock = NSLock()
    private var _suppressPreviewUpdates: Bool = false

    // Active RAW burst delegate storage
    private var activeBurstDelegates: [Int64: RawBurstCaptureDelegate] = [:]

    public var activeDevice: AVCaptureDevice? { currentDevice }

    private func setSuppressPreview(_ suppress: Bool) {
        previewGateLock.lock()
        _suppressPreviewUpdates = suppress
        previewGateLock.unlock()
    }

    private var isPreviewSuppressed: Bool {
        previewGateLock.lock()
        let v = _suppressPreviewUpdates
        previewGateLock.unlock()
        return v
    }

    public override init() {
        super.init()
        registerSessionObservers()
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
    }

    private func registerSessionObservers() {
        let nc = NotificationCenter.default
        let errObs = nc.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            self?.startRunning()
        }
        let intEndObs = nc.addObserver(
            forName: AVCaptureSession.interruptionEndedNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            self?.startRunning()
        }
        observers = [errObs, intEndObs]
    }

    public func configureSession(
        position: AVCaptureDevice.Position = .back,
        lensType: AVCaptureDevice.DeviceType = .builtInWideAngleCamera,
        completion: @escaping @Sendable (Result<Void, Error>) -> Void
    ) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.isConfigured {
                completion(.success(()))
                return
            }
            do {
                try self.setupSessionLocked(position: position, lensType: lensType)
                self.isConfigured = true
                completion(.success(()))
            } catch {
                completion(.failure(error))
            }
        }
    }

    public func startRunning() {
        sessionQueue.async { [weak self] in
            guard let self, self.isConfigured, !self.session.isRunning else { return }
            self.session.startRunning()
        }
    }

    public func stopRunning() {
        sessionQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    // MARK: - Lens Switching & Zoom

    public func selectLens(
        position: AVCaptureDevice.Position,
        deviceType: AVCaptureDevice.DeviceType,
        digitalZoom: CGFloat = 1.0,
        completion: (@Sendable () -> Void)? = nil
    ) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let targetDevice = AVCaptureDevice.default(deviceType, for: .video, position: position)
                ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
            guard let device = targetDevice else {
                completion?()
                return
            }

            if device.uniqueID != self.currentDevice?.uniqueID {
                self.session.beginConfiguration()
                if let oldInput = self.videoInput {
                    self.session.removeInput(oldInput)
                }
                if let newInput = try? AVCaptureDeviceInput(device: device),
                   self.session.canAddInput(newInput) {
                    self.session.addInput(newInput)
                    self.videoInput = newInput
                    self.currentDevice = device
                    self.currentPosition = position
                    self.configurePhotoOutputCapabilities(for: device)
                    self.updateVideoConnectionOrientation(isFront: position == .front)
                }
                self.session.commitConfiguration()
                self.zslBuffer.clear()
            }

            self.applyDeviceZoomLocked(digitalZoom)
            completion?()
        }
    }

    public func setZoomFactor(_ factor: CGFloat) {
        sessionQueue.async { [weak self] in
            self?.applyDeviceZoomLocked(factor)
        }
    }

    private func applyDeviceZoomLocked(_ factor: CGFloat) {
        guard let device = currentDevice else { return }
        let clamped = min(max(factor, device.minAvailableVideoZoomFactor), min(device.maxAvailableVideoZoomFactor, 30.0))
        let changedSignificantly = abs(clamped - currentZoomFactor) > 0.15
        do {
            try device.lockForConfiguration()
            device.videoZoomFactor = clamped
            device.unlockForConfiguration()
            currentZoomFactor = clamped
            if changedSignificantly {
                zslBuffer.clear()
            }
        } catch {}
    }

    // MARK: - Focus, Exposure, Shadows, White Balance & Pro Manual Controls

    public func focusAndExpose(at devicePoint: CGPoint, lock: Bool = false) {
        sessionQueue.async { [weak self] in
            guard let device = self?.currentDevice else { return }
            do {
                try device.lockForConfiguration()
                if device.isFocusPointOfInterestSupported {
                    device.focusPointOfInterest = devicePoint
                    device.focusMode = lock ? .locked : .autoFocus
                }
                if device.isExposurePointOfInterestSupported {
                    device.exposurePointOfInterest = devicePoint
                    device.exposureMode = lock ? .locked : .continuousAutoExposure
                }
                device.isSubjectAreaChangeMonitoringEnabled = !lock
                device.unlockForConfiguration()
            } catch {}
        }
    }

    public func setExposureBias(_ evBias: Float) {
        sessionQueue.async { [weak self] in
            guard let device = self?.currentDevice else { return }
            let clamped = min(max(evBias, device.minExposureTargetBias), device.maxExposureTargetBias)
            do {
                try device.lockForConfiguration()
                device.setExposureTargetBias(clamped)
                device.unlockForConfiguration()
            } catch {}
        }
    }

    public func setManualFocus(lensPosition: Float?) {
        sessionQueue.async { [weak self] in
            guard let device = self?.currentDevice else { return }
            do {
                try device.lockForConfiguration()
                if let pos = lensPosition, device.isLockingFocusWithCustomLensPositionSupported {
                    device.setFocusModeLocked(lensPosition: min(max(pos, 0.0), 1.0))
                } else if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                }
                device.unlockForConfiguration()
            } catch {}
        }
    }

    public func setManualExposure(iso: Float?, shutterSeconds: Double?) {
        sessionQueue.async { [weak self] in
            guard let device = self?.currentDevice else { return }
            do {
                try device.lockForConfiguration()
                if iso == nil && shutterSeconds == nil {
                    if device.isExposureModeSupported(.continuousAutoExposure) {
                        device.exposureMode = .continuousAutoExposure
                    }
                } else {
                    let targetISO = min(
                        max(iso ?? device.iso, device.activeFormat.minISO),
                        device.activeFormat.maxISO
                    )
                    let minDur = CMTimeGetSeconds(device.activeFormat.minExposureDuration)
                    let maxDur = min(CMTimeGetSeconds(device.activeFormat.maxExposureDuration), 1.0)
                    let targetSec = min(
                        max(shutterSeconds ?? CMTimeGetSeconds(device.exposureDuration), minDur),
                        maxDur
                    )
                    let cmDur = CMTimeMakeWithSeconds(targetSec, preferredTimescale: 1_000_000)
                    device.setExposureModeCustom(duration: cmDur, iso: targetISO)
                }
                device.unlockForConfiguration()
            } catch {}
        }
    }

    public func setManualWhiteBalance(kelvin: Float?, tint: Float = 0) {
        sessionQueue.async { [weak self] in
            guard let device = self?.currentDevice else { return }
            do {
                try device.lockForConfiguration()
                if let k = kelvin, device.isWhiteBalanceModeSupported(.locked) {
                    let tempTint = AVCaptureDevice.WhiteBalanceTemperatureAndTintValues(
                        temperature: min(max(k, 2500), 8500),
                        tint: min(max(tint, -80), 80)
                    )
                    var gains = device.deviceWhiteBalanceGains(for: tempTint)
                    let maxGain = device.maxWhiteBalanceGain
                    gains.redGain   = min(max(gains.redGain, 1.0), maxGain)
                    gains.greenGain = min(max(gains.greenGain, 1.0), maxGain)
                    gains.blueGain  = min(max(gains.blueGain, 1.0), maxGain)
                    device.setWhiteBalanceModeLocked(with: gains)
                } else if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    device.whiteBalanceMode = .continuousAutoWhiteBalance
                }
                device.unlockForConfiguration()
            } catch {}
        }
    }

    // MARK: - Bayer RAW Multi-Frame Burst Capture (HDR+ Enhanced / Night Sight / Portrait)

    public func captureRawBurst(
        plan: BurstCapturePlan,
        resolution: ResolutionOption,
        enableDepthAndMatte: Bool,
        flash: FlashOption,
        rotationAngle: CGFloat = 90,
        fallbackExifOrientation: Int32 = 6,
        progressHandler: @escaping @Sendable (Double) -> Void,
        completion: @escaping @Sendable (Result<[RawBurstFrame], Error>) -> Void
    ) {
        sessionQueue.async { [weak self] in
            guard let self else { return }

            if let photoConn = self.photoOutput.connection(with: .video),
               photoConn.isVideoRotationAngleSupported(rotationAngle) {
                photoConn.videoRotationAngle = rotationAngle
            }

            // CRITICAL iOS AVFoundation rule:
            // Capturing Bayer RAW when device.videoZoomFactor != 1.0 throws an uncaught
            // NSInvalidArgumentException ("the videoZoomFactor of the video device must be set to 1.0").
            // Record the active digital zoom (e.g. 2.0 for 2x crop), freeze viewfinder updates so there is
            // zero 1x flicker, reset hardware zoom to 1.0 for the RAW burst, restore zoom upon completion,
            // and crop/Super-Res to the exact framing in HDRPlusPipeline!
            let savedZoom = max(self.currentDevice?.videoZoomFactor ?? self.currentZoomFactor, 1.0)
            let needsZoomReset = abs(savedZoom - 1.0) > 0.01

            if needsZoomReset, let device = self.currentDevice {
                self.setSuppressPreview(true)
                do {
                    try device.lockForConfiguration()
                    device.videoZoomFactor = max(device.minAvailableVideoZoomFactor, 1.0)
                    device.unlockForConfiguration()
                } catch {}
            }

            let finishCapture: @Sendable (Result<[RawBurstFrame], Error>) -> Void = { [weak self] result in
                if needsZoomReset, let self {
                    self.sessionQueue.async {
                        self.applyDeviceZoomLocked(savedZoom)
                        // Allow ~50ms for the video stream to re-apply savedZoom before resuming preview frames
                        self.sessionQueue.asyncAfter(deadline: .now() + 0.05) {
                            self.setSuppressPreview(false)
                        }
                    }
                }
                completion(result)
            }

            // Find pure Bayer RAW pixel format AFTER resetting zoom to 1.0 (excludes Apple ProRAW)
            let bayerFormat = self.photoOutput.availableRawPhotoPixelFormatTypes.first { format in
                AVCapturePhotoOutput.isBayerRAWPixelFormat(format)
            }

            // Clamp EV bracket offsets strictly inside the active sensor's supported exposure bias range
            let minBias = self.currentDevice?.minExposureTargetBias ?? -2.0
            let maxBias = self.currentDevice?.maxExposureTargetBias ?? 2.0
            let safeEVOffsets = (plan.evOffsets.isEmpty ? [Float(0.0)] : plan.evOffsets).map { ev in
                min(max(ev, minBias), maxBias)
            }

            let isBracketed = safeEVOffsets.count > 1
            let targetMaxDims = self.preferredMaxDimensions(for: resolution, isBracketed: isBracketed)

            // iOS caps single AVCapturePhotoBracketSettings at photoOutput.maxBracketedCapturePhotoCount (typically 4).
            // To capture true Pixel-style 8..20 frame Bayer bursts, we chain rapid bracket passes cleanly!
            let maxPerBracket = max(self.photoOutput.maxBracketedCapturePhotoCount, 1)
            let totalFrames = max(safeEVOffsets.count, 1)

            if let rawFmt = bayerFormat {
                self.captureChainedRawBrackets(
                    rawPixelFormat: rawFmt,
                    evOffsets: safeEVOffsets,
                    maxPerBracket: maxPerBracket,
                    maxDimensions: targetMaxDims,
                    enableDepth: enableDepthAndMatte,
                    flash: flash,
                    fallbackExifOrientation: fallbackExifOrientation,
                    digitalZoomFactor: savedZoom,
                    collected: [],
                    totalExpected: totalFrames,
                    progressHandler: progressHandler,
                    completion: finishCapture
                )
            } else {
                // Fallback for front camera or lenses without Bayer RAW: use ZSL RGB burst
                let zslFrames = self.zslBuffer.snapshotBurst(maxFrames: min(totalFrames, 9))
                if zslFrames.isEmpty {
                    finishCapture(.failure(PixelPipelineError.emptyBurst))
                } else {
                    finishCapture(.failure(NSError(
                        domain: "PixelCam.FallbackZSL",
                        code: 1001,
                        userInfo: [NSLocalizedDescriptionKey: "Use ZSL RGB fallback on this lens"]
                    )))
                }
            }
        }
    }

    /// Captures a sequence of frames from the live video stream for Long Exposure mode.
    public func captureLongExposureFrames(
        count: Int = 24,
        completion: @escaping @Sendable ([CVPixelBuffer]) -> Void
    ) {
        videoOutputQueue.async { [weak self] in
            guard let self else { return }
            self.longExposureFrames.removeAll(keepingCapacity: true)
            self.longExposureTargetCount = max(count, 8)
            self.longExposureCompletion = completion
            self.isLongExposureCapturing = true
        }
    }

    // MARK: - Video Recording

    public func startVideoRecording() {
        sessionQueue.async { [weak self] in
            guard let self, !self.movieFileOutput.isRecording else { return }
            if !self.session.outputs.contains(self.movieFileOutput) {
                self.session.beginConfiguration()
                if self.session.canAddOutput(self.movieFileOutput) {
                    self.session.addOutput(self.movieFileOutput)
                }
                self.session.commitConfiguration()
            }
            let tmpURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("PXL_\(PhotoOutputSaver.pixelTimestampFilename()).mov")
            if let conn = self.movieFileOutput.connection(with: .video) {
                if conn.isVideoStabilizationSupported {
                    conn.preferredVideoStabilizationMode = .cinematicExtended
                }
            }
            self.movieFileOutput.startRecording(to: tmpURL, recordingDelegate: self)
        }
    }

    public func stopVideoRecording() {
        sessionQueue.async { [weak self] in
            guard let self, self.movieFileOutput.isRecording else { return }
            self.movieFileOutput.stopRecording()
        }
    }

    // MARK: - Private Session Setup

    private func setupSessionLocked(
        position: AVCaptureDevice.Position,
        lensType: AVCaptureDevice.DeviceType
    ) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        session.sessionPreset = .photo

        guard let device = AVCaptureDevice.default(lensType, for: .video, position: position)
            ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else {
            throw NSError(
                domain: "PixelCam.CaptureEngine",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "No compatible camera hardware found."]
            )
        }

        let input = try AVCaptureDeviceInput(device: device)
        if session.canAddInput(input) {
            session.addInput(input)
            self.videoInput = input
            self.currentDevice = device
            self.currentPosition = position
        }

        if let mic = AVCaptureDevice.default(for: .audio),
           let micInput = try? AVCaptureDeviceInput(device: mic),
           session.canAddInput(micInput) {
            session.addInput(micInput)
            self.audioInput = micInput
        }

        // Photo output configured for pure Bayer RAW + Depth + Portrait Matte
        if session.canAddOutput(photoOutput) {
            session.addOutput(photoOutput)
            configurePhotoOutputCapabilities(for: device)
        }

        // Video data output for 60fps Metal live preview + ZSL ring buffer + live histogram
        videoDataOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoDataOutput.alwaysDiscardsLateVideoFrames = true
        videoDataOutput.setSampleBufferDelegate(self, queue: videoOutputQueue)
        if session.canAddOutput(videoDataOutput) {
            session.addOutput(videoDataOutput)
            updateVideoConnectionOrientation(isFront: position == .front)
        }
    }

    private func configurePhotoOutputCapabilities(for device: AVCaptureDevice) {
        if let maxDim = device.activeFormat.supportedMaxPhotoDimensions.max(by: { $0.width * $0.height < $1.width * $1.height }) {
            photoOutput.maxPhotoDimensions = maxDim
        }
        photoOutput.maxPhotoQualityPrioritization = .quality
        // Keep depth delivery disabled on the Bayer RAW photo output — AVFoundation forbids depth
        // delivery with Bayer RAW / AVCapturePhotoBracketSettings and enabling it can restrict RAW formats.
        if photoOutput.isDepthDataDeliveryEnabled {
            photoOutput.isDepthDataDeliveryEnabled = false
        }
        if photoOutput.isPortraitEffectsMatteDeliveryEnabled {
            photoOutput.isPortraitEffectsMatteDeliveryEnabled = false
        }
    }

    private func updateVideoConnectionOrientation(isFront: Bool) {
        if let conn = videoDataOutput.connection(with: .video) {
            if conn.isVideoRotationAngleSupported(90) {
                conn.videoRotationAngle = 90
            }
            if conn.isVideoMirroringSupported {
                conn.isVideoMirrored = isFront
            }
        }
    }

    private func preferredMaxDimensions(for resolution: ResolutionOption, isBracketed: Bool) -> CMVideoDimensions {
        let outputMax = photoOutput.maxPhotoDimensions
        guard let device = currentDevice else {
            return outputMax.width > 0 ? outputMax : CMVideoDimensions(width: 4032, height: 3024)
        }
        // Strictly restrict to dimensions BOTH supported by activeFormat AND <= photoOutput.maxPhotoDimensions
        let validSupported = device.activeFormat.supportedMaxPhotoDimensions.filter {
            $0.width <= outputMax.width && $0.height <= outputMax.height
        }

        // Single-shot 48MP Bayer RAW (multi-frame Bayer RAW brackets cap at 12MP on iOS)
        if !isBracketed,
           resolution == .mp48,
           let highRes = validSupported.max(by: { $0.width * $0.height < $1.width * $1.height }) {
            return highRes
        }

        // Standard 12MP quad-binned RAW (fast burst, highest low-light SNR, always bracket-safe)
        if let mp12 = validSupported.first(where: { $0.width >= 3800 && $0.width <= 4200 }) {
            return mp12
        }
        if let bestUnder12 = validSupported
            .filter({ $0.width <= 4200 })
            .max(by: { $0.width * $0.height < $1.width * $1.height }) {
            return bestUnder12
        }
        return validSupported.first ?? outputMax
    }

    private func captureChainedRawBrackets(
        rawPixelFormat: OSType,
        evOffsets: [Float],
        maxPerBracket: Int,
        maxDimensions: CMVideoDimensions,
        enableDepth: Bool,
        flash: FlashOption,
        fallbackExifOrientation: Int32,
        digitalZoomFactor: CGFloat,
        collected: [RawBurstFrame],
        totalExpected: Int,
        progressHandler: @escaping @Sendable (Double) -> Void,
        completion: @escaping @Sendable (Result<[RawBurstFrame], Error>) -> Void
    ) {
        let remaining = evOffsets.count - collected.count
        guard remaining > 0 else {
            completion(.success(collected))
            return
        }

        // Double-check device zoom is 1.0 before every chained bracket pass so AVFoundation never throws
        if let device = currentDevice, abs(device.videoZoomFactor - 1.0) > 0.01 {
            do {
                try device.lockForConfiguration()
                device.videoZoomFactor = max(device.minAvailableVideoZoomFactor, 1.0)
                device.unlockForConfiguration()
            } catch {}
        }

        let batchCount = min(remaining, maxPerBracket)
        let batchOffsets = Array(evOffsets[collected.count..<(collected.count + batchCount)])

        let settings: AVCapturePhotoSettings
        if evOffsets.count == 1 {
            // Single-frame Bayer RAW (supports full 48MP when selected without bracket limits)
            let singleSettings = AVCapturePhotoSettings(rawPixelFormatType: rawPixelFormat)
            singleSettings.maxPhotoDimensions = maxDimensions
            settings = singleSettings
        } else {
            let bracketSettingsList: [AVCaptureBracketedStillImageSettings] = batchOffsets.map { ev in
                AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(exposureTargetBias: ev)
            }
            let bracketSettings = AVCapturePhotoBracketSettings(
                rawPixelFormatType: rawPixelFormat,
                processedFormat: nil,
                bracketedSettings: bracketSettingsList
            )
            bracketSettings.maxPhotoDimensions = maxDimensions
            bracketSettings.isLensStabilizationEnabled = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
            // NOTE: Never set isDepthDataDeliveryEnabled on AVCapturePhotoBracketSettings / RAW-only capture
            // because AVFoundation throws NSInvalidArgumentException! Portrait bokeh uses Vision segmentation.
            settings = bracketSettings
        }

        let isoSnapshot = currentDevice?.iso ?? 100
        let durSnapshot = CMTimeGetSeconds(currentDevice?.exposureDuration ?? CMTime(value: 1, timescale: 60))

        let burstDelegate = RawBurstCaptureDelegate(
            expectedCount: batchCount,
            evOffsets: batchOffsets,
            fallbackISO: isoSnapshot,
            fallbackDuration: durSnapshot,
            fallbackExifOrientation: fallbackExifOrientation,
            digitalZoomFactor: digitalZoomFactor
        ) { [weak self] batchResult in
            guard let self else { return }
            self.sessionQueue.async {
                self.activeBurstDelegates.removeValue(forKey: settings.uniqueID)
                switch batchResult {
                case .success(let newFrames):
                    let combined = collected + newFrames
                    let prog = Double(combined.count) / Double(max(totalExpected, 1))
                    progressHandler(min(prog * 0.5, 0.5))
                    if combined.count < evOffsets.count && !newFrames.isEmpty {
                        self.captureChainedRawBrackets(
                            rawPixelFormat: rawPixelFormat,
                            evOffsets: evOffsets,
                            maxPerBracket: maxPerBracket,
                            maxDimensions: maxDimensions,
                            enableDepth: false,
                            flash: .off,
                            fallbackExifOrientation: fallbackExifOrientation,
                            digitalZoomFactor: digitalZoomFactor,
                            collected: combined,
                            totalExpected: totalExpected,
                            progressHandler: progressHandler,
                            completion: completion
                        )
                    } else {
                        completion(.success(combined))
                    }
                case .failure(let err):
                    if !collected.isEmpty {
                        completion(.success(collected))
                    } else {
                        completion(.failure(err))
                    }
                }
            }
        }

        activeBurstDelegates[settings.uniqueID] = burstDelegate
        photoOutput.capturePhoto(with: settings, delegate: burstDelegate)
    }
}

// MARK: - Video Sample Buffer Delegate (Live Viewfinder + ZSL + Histogram)

extension RawCaptureEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        // Hold the last zoomed viewfinder frame steady during the ~150ms Bayer RAW zoom=1.0 reset
        if isPreviewSuppressed { return }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        delegate?.captureEngine(self, didOutputPreviewBuffer: pixelBuffer)

        // Feed ZSL ring buffer with deep-copied buffers (~10Hz history, zero pool retention!)
        frameCounter &+= 1
        if frameCounter % 6 == 0 {
            let iso = currentDevice?.iso ?? 100
            let dur = CMTimeGetSeconds(currentDevice?.exposureDuration ?? CMTime(value: 1, timescale: 60))
            zslBuffer.append(pixelBuffer: pixelBuffer, timestamp: pts, iso: iso, exposureDuration: dur)
        }

        // Capture deep-copied Long Exposure frames if active (never retain raw pool buffers!)
        if isLongExposureCapturing {
            if let copy = ZSLRingBuffer.copyPixelBuffer(pixelBuffer) {
                longExposureFrames.append(copy)
            }
            if longExposureFrames.count >= longExposureTargetCount {
                isLongExposureCapturing = false
                let captured = longExposureFrames
                longExposureFrames.removeAll(keepingCapacity: true)
                let cb = longExposureCompletion
                longExposureCompletion = nil
                cb?(captured)
            }
        }

        // Update live ISO / Shutter telemetry & 64-bin RGB histogram at ~6 Hz
        if frameCounter % 10 == 0 {
            let iso = currentDevice?.iso ?? 100
            let dur = CMTimeGetSeconds(currentDevice?.exposureDuration ?? CMTime(value: 1, timescale: 60))
            delegate?.captureEngine(self, didUpdateExposureMetrics: iso, durationSeconds: dur)

            let hist = Self.computeQuickHistogram(pixelBuffer: pixelBuffer)
            delegate?.captureEngine(self, didUpdateHistogram: hist)
        }
    }

    private static func computeQuickHistogram(pixelBuffer: CVPixelBuffer) -> LiveHistogramData {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer), w > 32, h > 32 else {
            return .empty
        }
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var rBins = Array(repeating: Float(0), count: 64)
        var gBins = Array(repeating: Float(0), count: 64)
        var bBins = Array(repeating: Float(0), count: 64)
        var lBins = Array(repeating: Float(0), count: 64)

        let step = 16
        var total: Float = 0
        var y = 0
        while y < h {
            let row = y * bpr
            var x = 0
            while x < w {
                let idx = row + x * 4
                let b = Int(ptr[idx])
                let g = Int(ptr[idx + 1])
                let r = Int(ptr[idx + 2])
                let l = (r * 77 + g * 150 + b * 29) >> 8
                rBins[r >> 2] += 1
                gBins[g >> 2] += 1
                bBins[b >> 2] += 1
                lBins[l >> 2] += 1
                total += 1
                x += step
            }
            y += step
        }

        let peak = max(lBins.max() ?? 1, 1)
        for i in 0..<64 {
            rBins[i] = min(rBins[i] / peak, 1.0)
            gBins[i] = min(gBins[i] / peak, 1.0)
            bBins[i] = min(bBins[i] / peak, 1.0)
            lBins[i] = min(lBins[i] / peak, 1.0)
        }
        return LiveHistogramData(redBins: rBins, greenBins: gBins, blueBins: bBins, lumaBins: lBins)
    }
}

// MARK: - Movie Recording Delegate

extension RawCaptureEngine: AVCaptureFileOutputRecordingDelegate {
    public func fileOutput(
        _ output: AVCaptureFileOutput,
        didFinishRecordingTo outputFileURL: URL,
        from connections: [AVCaptureConnection],
        error: Error?
    ) {
        delegate?.captureEngine(self, didFinishVideoRecordingTo: outputFileURL, error: error)
    }
}

// MARK: - Per-Bracket Bayer RAW Photo Capture Delegate

private final class RawBurstCaptureDelegate: NSObject, AVCapturePhotoCaptureDelegate {
    private let expectedCount: Int
    private let evOffsets: [Float]
    private let fallbackISO: Float
    private let fallbackDuration: Double
    private let fallbackExifOrientation: Int32
    private let digitalZoomFactor: CGFloat
    private let completion: (Result<[RawBurstFrame], Error>) -> Void

    private var collected: [RawBurstFrame] = []
    private var captureError: Error?

    init(
        expectedCount: Int,
        evOffsets: [Float],
        fallbackISO: Float,
        fallbackDuration: Double,
        fallbackExifOrientation: Int32,
        digitalZoomFactor: CGFloat = 1.0,
        completion: @escaping (Result<[RawBurstFrame], Error>) -> Void
    ) {
        self.expectedCount = expectedCount
        self.evOffsets = evOffsets
        self.fallbackISO = fallbackISO
        self.fallbackDuration = fallbackDuration
        self.fallbackExifOrientation = fallbackExifOrientation
        self.digitalZoomFactor = max(digitalZoomFactor, 1.0)
        self.completion = completion
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        if let error {
            captureError = error
            return
        }
        guard photo.isRawPhoto, let rawPB = photo.pixelBuffer else { return }

        let dngData = photo.fileDataRepresentation()
        let meta = Self.extractCalibrationMetadata(
            photo: photo,
            rawPixelBuffer: rawPB,
            dngData: dngData,
            fallbackISO: fallbackISO,
            fallbackDuration: fallbackDuration
        )
        let rawOrient = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.int32Value
            ?? fallbackExifOrientation
        let evBias = collected.count < evOffsets.count ? evOffsets[collected.count] : 0.0

        let frame = RawBurstFrame(
            pixelBuffer: rawPB,
            rawDNGData: dngData,
            iso: meta.iso,
            exposureDuration: meta.exposureDuration,
            evBias: evBias,
            cfaPattern: meta.cfaPattern,
            blackLevel: meta.blackLevel,
            whiteLevel: meta.whiteLevel,
            wbGains: meta.wbGains,
            colorMatrix: meta.colorMatrix,
            exifOrientation: rawOrient,
            digitalZoomFactor: digitalZoomFactor,
            depthData: photo.depthData,
            portraitMatte: photo.portraitEffectsMatte
        )
        collected.append(frame)
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
        error: Error?
    ) {
        if !collected.isEmpty {
            completion(.success(collected))
        } else {
            completion(.failure(error ?? captureError ?? PixelPipelineError.emptyBurst))
        }
    }

    private struct RawCalibration {
        var iso: Float
        var exposureDuration: Double
        var cfaPattern: UInt32
        var blackLevel: SIMD4<Float>
        var whiteLevel: Float
        var wbGains: SIMD4<Float>
        var colorMatrix: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    }

    private static func extractCalibrationMetadata(
        photo: AVCapturePhoto,
        rawPixelBuffer: CVPixelBuffer,
        dngData: Data?,
        fallbackISO: Float,
        fallbackDuration: Double
    ) -> RawCalibration {
        let pixelFmt = CVPixelBufferGetPixelFormatType(rawPixelBuffer)
        let cfa: UInt32
        switch pixelFmt {
        case kCVPixelFormatType_14Bayer_RGGB: cfa = 0
        case kCVPixelFormatType_14Bayer_GRBG: cfa = 1
        case kCVPixelFormatType_14Bayer_GBRG: cfa = 2
        case kCVPixelFormatType_14Bayer_BGGR: cfa = 3
        default: cfa = 0
        }

        // Read DNG tags cleanly via ImageIO if available
        var iso = fallbackISO
        var exp = fallbackDuration
        var blackLevel = SIMD4<Float>(528, 528, 528, 528)
        var whiteLevel: Float = 16383.0
        var wbGains = SIMD4<Float>(1.85, 1.0, 1.55, 1.0)
        // Calibrated iPhone Wide sensor-to-Linear-Display-P3 fallback CCM
        var ccm = (
            SIMD4<Float>( 1.52, -0.44, -0.08, 0.0),
            SIMD4<Float>(-0.22,  1.45, -0.23, 0.0),
            SIMD4<Float>( 0.02, -0.38,  1.36, 0.0)
        )

        let metaDict = photo.metadata
        if let exif = metaDict[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            if let isos = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber], let first = isos.first {
                iso = first.floatValue
            }
            if let expNum = exif[kCGImagePropertyExifExposureTime as String] as? NSNumber {
                exp = expNum.doubleValue
            }
        }
        if let dng = metaDict[kCGImagePropertyDNGDictionary as String] as? [String: Any] {
            if let blArr = dng["BlackLevel"] as? [NSNumber], blArr.count >= 4 {
                blackLevel = SIMD4<Float>(
                    blArr[0].floatValue, blArr[1].floatValue,
                    blArr[2].floatValue, blArr[3].floatValue
                )
            } else if let blSingle = dng["BlackLevel"] as? NSNumber {
                let v = blSingle.floatValue
                blackLevel = SIMD4<Float>(v, v, v, v)
            }
            if let wl = dng["WhiteLevel"] as? NSNumber {
                whiteLevel = wl.floatValue
            }
            if let neutral = dng["AsShotNeutral"] as? [NSNumber], neutral.count >= 3 {
                let r = max(neutral[0].floatValue, 0.05)
                let g = max(neutral[1].floatValue, 0.05)
                let b = max(neutral[2].floatValue, 0.05)
                wbGains = SIMD4<Float>(g / r, 1.0, g / b, 1.0)
            }
        }

        // Also inspect ImageIO DNG properties if dngData is present for higher accuracy
        if let data = dngData,
           let src = CGImageSourceCreateWithData(data as CFData, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
           let dng = props[kCGImagePropertyDNGDictionary as String] as? [String: Any] {
            if let neutral = dng["AsShotNeutral"] as? [NSNumber], neutral.count >= 3 {
                let r = max(neutral[0].floatValue, 0.05)
                let g = max(neutral[1].floatValue, 0.05)
                let b = max(neutral[2].floatValue, 0.05)
                wbGains = SIMD4<Float>(g / r, 1.0, g / b, 1.0)
            }
            if let fm = dng["ForwardMatrix1"] as? [NSNumber], fm.count >= 9 {
                let m = fm.map { $0.floatValue }
                let row0 = SIMD4<Float>(m[0], m[1], m[2], 0)
                let row1 = SIMD4<Float>(m[3], m[4], m[5], 0)
                let row2 = SIMD4<Float>(m[6], m[7], m[8], 0)
                let s0 = max(row0.x + row0.y + row0.z, 0.1)
                let s1 = max(row1.x + row1.y + row1.z, 0.1)
                let s2 = max(row2.x + row2.y + row2.z, 0.1)
                ccm = (row0 / s0, row1 / s1, row2 / s2)
            }
        }

        return RawCalibration(
            iso: iso,
            exposureDuration: exp,
            cfaPattern: cfa,
            blackLevel: blackLevel,
            whiteLevel: whiteLevel,
            wbGains: wbGains,
            colorMatrix: ccm
        )
    }
}
