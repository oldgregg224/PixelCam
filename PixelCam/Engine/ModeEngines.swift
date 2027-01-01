//
//  ModeEngines.swift
//  PixelCam
//
//  Computational engines for specialized Google Pixel Camera modes:
//   - Night Sight & Astrophotography burst schedule planner
//   - Portrait Mode LiDAR/Disparity + Hair-Matte optical bokeh renderer
//   - Motion Modes: Action Pan (Vision person/subject segmentation + directional blur)
//     & Long Exposure (silky temporal light-trail / water stacker)
//

import AVFoundation
import CoreImage
import CoreVideo
import Foundation
import Metal
import Vision
import simd

// MARK: - Night Sight & Astrophotography Planner

public struct BurstCapturePlan: Sendable {
    public let frameCount: Int
    public let evOffsets: [Float]
    public let isAstrophotography: Bool
    public let recommendedMaxExposureSeconds: Double
    public let estimatedCaptureDurationSeconds: Double

    /// Computes Google HDR+ / Night Sight / Astrophotography burst schedule.
    public static func plan(
        mode: CameraMode,
        hdrPlusMode: HDRPlusMode,
        tuning: LibPatcherConfig,
        currentISO: Float,
        isTripodStable: Bool,
        astroEnabled: Bool
    ) -> BurstCapturePlan {
        switch mode {
        case .nightSight:
            let triggerAstro = astroEnabled && isTripodStable && currentISO >= 400
            if triggerAstro {
                // Astrophotography: 15 long-exposure frames merged with star-safe alignment
                let frames = min(max(tuning.frameCount, 15), 24)
                return BurstCapturePlan(
                    frameCount: frames,
                    evOffsets: Array(repeating: 0.0, count: frames),
                    isAstrophotography: true,
                    recommendedMaxExposureSeconds: 1.0,
                    estimatedCaptureDurationSeconds: Double(frames) * 1.05
                )
            } else {
                let frames = min(max(tuning.frameCount + 4, 12), 20)
                // Mostly 0 EV shadow-gathering frames + 2 underexposed frames for city streetlamps
                var offsets = Array(repeating: Float(0.0), count: frames - 2)
                offsets.append(tuning.highlightProtectEV)
                offsets.append(tuning.highlightProtectEV * 1.3)
                return BurstCapturePlan(
                    frameCount: frames,
                    evOffsets: offsets,
                    isAstrophotography: false,
                    recommendedMaxExposureSeconds: 1.0 / 6.0,
                    estimatedCaptureDurationSeconds: Double(frames) * 0.18
                )
            }

        case .photo, .portrait:
            let baseCount = max(min(tuning.frameCount, 16), 5)
            // Classic Google HDR+ strategy: majority slightly underexposed to NEVER clip highlights,
            // plus 0 EV anchor frames for rich clean shadow SNR!
            let underCount = max(baseCount / 2, 2)
            let neutralCount = baseCount - underCount
            var offsets: [Float] = []
            offsets.append(contentsOf: Array(repeating: tuning.highlightProtectEV, count: underCount))
            offsets.append(contentsOf: Array(repeating: 0.0, count: neutralCount))
            return BurstCapturePlan(
                frameCount: baseCount,
                evOffsets: offsets,
                isAstrophotography: false,
                recommendedMaxExposureSeconds: 1.0 / 15.0,
                estimatedCaptureDurationSeconds: hdrPlusMode == .hdrPlusZSL ? 0.05 : Double(baseCount) * 0.07
            )

        case .longExposure:
            return BurstCapturePlan(
                frameCount: 24,
                evOffsets: Array(repeating: 0.0, count: 24),
                isAstrophotography: false,
                recommendedMaxExposureSeconds: 1.0 / 12.0,
                estimatedCaptureDurationSeconds: 2.2
            )

        case .actionPan:
            return BurstCapturePlan(
                frameCount: 6,
                evOffsets: Array(repeating: -0.3, count: 6),
                isAstrophotography: false,
                recommendedMaxExposureSeconds: 1.0 / 120.0,
                estimatedCaptureDurationSeconds: 0.45
            )

        default:
            return BurstCapturePlan(
                frameCount: 1,
                evOffsets: [0.0],
                isAstrophotography: false,
                recommendedMaxExposureSeconds: 1.0 / 30.0,
                estimatedCaptureDurationSeconds: 0.1
            )
        }
    }
}

// MARK: - Portrait Mode Optical Bokeh Engine

public final class PortraitDepthEngine: @unchecked Sendable {
    private let context: MetalContext

    public init(context: MetalContext) {
        self.context = context
    }

    public func applyOpticalBokeh(
        colorTexture: MTLTexture,
        depthData: AVDepthData?,
        portraitMatte: AVPortraitEffectsMatte?,
        apertureFStop: Float = 2.0,
        relightStrength: Float = 0.45
    ) throws -> MTLTexture {
        guard let depthData else { return colorTexture }

        let convertedDepth = depthData.converting(toDepthDataType: kCVPixelFormatType_DisparityFloat32)
        guard let dispTex = uploadFloat32Texture(from: convertedDepth.depthDataMap) else {
            return colorTexture
        }

        let matteTex: MTLTexture
        if let matte = portraitMatte,
           let uploaded = uploadNormalizedMaskTexture(from: matte.mattingImage) {
            matteTex = uploaded
        } else if let fallback = generateFallbackVisionMask(from: colorTexture) {
            matteTex = fallback
        } else {
            return colorTexture
        }

        let bokehPSO = try context.computePipeline(named: "portrait_optical_bokeh")
        guard let outTex = context.makeTexture(
            width: colorTexture.width,
            height: colorTexture.height,
            pixelFormat: colorTexture.pixelFormat
        ),
              let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return colorTexture
        }

        let focusDisp = sampleCenterDisparity(convertedDepth.depthDataMap)
        // Map f-stop (f/1.4 -> strong blur, f/8.0 -> mild blur)
        let apertureScale = max(min(2.8 / max(apertureFStop, 1.2), 1.5), 0.15)
        var params = PortraitBokehParams(
            focusDisparity: focusDisp,
            maxBlurRadius: 34.0,
            apertureScale: apertureScale,
            specularBoost: 0.75,
            relightStrength: relightStrength,
            sampleCount: 48
        )

        enc.setTexture(colorTexture, index: 0)
        enc.setTexture(dispTex, index: 1)
        enc.setTexture(matteTex, index: 2)
        enc.setTexture(outTex, index: 3)
        enc.setBytes(&params, length: MemoryLayout<PortraitBokehParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: bokehPSO, width: outTex.width, height: outTex.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        return outTex
    }

    private func sampleCenterDisparity(_ pixelBuffer: CVPixelBuffer) -> Float {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer), w > 4, h > 4 else { return 0.5 }
        let rowPtr = base.advanced(by: (h / 2) * bpr).assumingMemoryBound(to: Float.self)
        let val = rowPtr[w / 2]
        return val.isFinite ? val : 0.5
    }

    private func uploadFloat32Texture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer),
              let tex = context.makeTexture(
                width: w, height: h, pixelFormat: .r32Float,
                usage: [.shaderRead], storageMode: .shared
              ) else { return nil }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bpr)
        return tex
    }

    private func uploadNormalizedMaskTexture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer),
              let tex = context.makeTexture(
                width: w, height: h, pixelFormat: .r8Unorm,
                usage: [.shaderRead], storageMode: .shared
              ) else { return nil }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bpr)
        return tex
    }

    private func generateFallbackVisionMask(from colorTexture: MTLTexture) -> MTLTexture? {
        guard let cgImage = context.makeCGImage(from: colorTexture, useDisplayP3: true) else { return nil }
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .accurate
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])
        guard let maskBuffer = request.results?.first?.pixelBuffer else { return nil }
        return uploadNormalizedMaskTexture(from: maskBuffer)
    }
}

// MARK: - Motion Mode Engine (Action Pan & Long Exposure)

public final class MotionModeEngine: @unchecked Sendable {
    private let context: MetalContext

    public init(context: MetalContext) {
        self.context = context
    }

    /// Combines a burst of viewfinder frames into a silky Long Exposure (water / light trails).
    public func renderLongExposure(frames: [CVPixelBuffer]) throws -> MTLTexture {
        guard let first = frames.first else { throw PixelPipelineError.emptyBurst }
        let w = CVPixelBufferGetWidth(first)
        let h = CVPixelBufferGetHeight(first)

        let accumPSO = try context.computePipeline(named: "long_exposure_accumulate")
        guard let accumMean = context.makeTexture(width: w, height: h, pixelFormat: .rgba16Float),
              let accumPeak = context.makeTexture(width: w, height: h, pixelFormat: .rgba16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        let linearCS = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? CGColorSpaceCreateDeviceRGB()

        for (index, pb) in frames.enumerated() {
            guard let frameTex = context.makeTexture(width: w, height: h, pixelFormat: .rgba16Float),
                  let cmd = context.commandQueue.makeCommandBuffer() else { continue }
            context.ciContext.render(
                CIImage(cvPixelBuffer: pb),
                to: frameTex,
                commandBuffer: cmd,
                bounds: CGRect(x: 0, y: 0, width: w, height: h),
                colorSpace: linearCS
            )
            if let enc = cmd.makeComputeCommandEncoder() {
                var fIndex = Float(index + 1)
                enc.setTexture(frameTex, index: 0)
                enc.setTexture(accumMean, index: 1)
                enc.setTexture(accumPeak, index: 2)
                enc.setBytes(&fIndex, length: MemoryLayout<Float>.stride, index: 0)
                context.dispatch2D(encoder: enc, pipeline: accumPSO, width: w, height: h)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        return accumMean
    }

    /// Segments the foreground subject via Vision and streaks the background along pan direction.
    public func renderActionPan(
        colorTexture: MTLTexture,
        panDirection: SIMD2<Float> = SIMD2<Float>(42.0, 0.0)
    ) throws -> MTLTexture {
        guard let cgImage = context.makeCGImage(from: colorTexture, useDisplayP3: true) else {
            return colorTexture
        }

        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .balanced
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try? handler.perform([request])

        guard let maskPB = request.results?.first?.pixelBuffer else {
            return colorTexture
        }

        // Upscale Vision mask cleanly to match colorTexture dimensions
        let maskCI = CIImage(cvPixelBuffer: maskPB)
        let scaleX = CGFloat(colorTexture.width) / max(maskCI.extent.width, 1)
        let scaleY = CGFloat(colorTexture.height) / max(maskCI.extent.height, 1)
        let scaledMask = maskCI.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))

        guard let maskTex = context.makeTexture(width: colorTexture.width, height: colorTexture.height, pixelFormat: .r8Unorm),
              let outTex  = context.makeTexture(width: colorTexture.width, height: colorTexture.height, pixelFormat: colorTexture.pixelFormat),
              let panPSO  = try? context.computePipeline(named: "action_pan_background_blur"),
              let cmd = context.commandQueue.makeCommandBuffer() else {
            return colorTexture
        }

        context.ciContext.render(
            scaledMask,
            to: maskTex,
            commandBuffer: cmd,
            bounds: CGRect(x: 0, y: 0, width: colorTexture.width, height: colorTexture.height),
            colorSpace: CGColorSpaceCreateDeviceGray()
        )
        if let enc = cmd.makeComputeCommandEncoder() {
            var vec = SIMD4<Float>(panDirection.x, panDirection.y, 1.0, 0.0)
            enc.setTexture(colorTexture, index: 0)
            enc.setTexture(maskTex, index: 1)
            enc.setTexture(outTex, index: 2)
            enc.setBytes(&vec, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: panPSO, width: outTex.width, height: outTex.height)
            enc.endEncoding()
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        return outTex
    }
}
