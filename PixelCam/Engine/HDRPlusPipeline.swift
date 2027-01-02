//
//  HDRPlusPipeline.swift
//  PixelCam
//
//  Full GPU implementation of Google Research's HDR+ & Handheld Multi-Frame Super-Resolution:
//    1. Unpacks 14-bit Bayer RAW frames + DNG calibration metadata (Black/White level, CCM, AWB)
//    2. Linearizes Bayer frames & builds 4-level alignment pyramids
//    3. Runs coarse-to-fine 16x16 tile alignment with quadratic sub-pixel refinement
//    4. Merges frames using noise-adaptive Wiener/Tukey shrinkage (or Sabre Super-Res drizzle >= 1.5x)
//    5. Demosaics with Malvar-He-Cutler gradient-corrected filter
//    6. Applies grain-preserving YCbCr denoise + Pixel Neutral AWB + Real Tone color science
//

import AVFoundation
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import simd

// MARK: - Captured Raw Frame Descriptor

public struct RawBurstFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    public let rawDNGData: Data?
    public let iso: Float
    public let exposureDuration: Double
    public let evBias: Float
    public let cfaPattern: UInt32          // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    public let blackLevel: SIMD4<Float>
    public let whiteLevel: Float
    public let wbGains: SIMD4<Float>       // (rGain, gGain, bGain, 1.0)
    public let colorMatrix: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    public let exifOrientation: Int32
    public let depthData: AVDepthData?
    public let portraitMatte: AVPortraitEffectsMatte?
}

public struct HDRPlusMergeResult {
    public let linearRGBTexture: MTLTexture
    public let mergedFrameCount: Int
    public let usedSuperRes: Bool
    public let estimatedSNRBoostDB: Float
    public let width: Int
    public let height: Int
}

public enum PixelPipelineError: Error, LocalizedError {
    case metalUnavailable
    case emptyBurst
    case textureAllocationFailed
    case commandEncodingFailed

    public var errorDescription: String? {
        switch self {
        case .metalUnavailable:        return "Metal GPU device is unavailable on this device."
        case .emptyBurst:              return "No frames were captured for HDR+ processing."
        case .textureAllocationFailed: return "Failed to allocate GPU textures for burst merge."
        case .commandEncodingFailed:   return "Metal command encoding failed."
        }
    }
}

// MARK: - HDR+ Computational Pipeline

public final class HDRPlusPipeline: @unchecked Sendable {
    private let context: MetalContext

    public init(context: MetalContext) {
        self.context = context
    }

    /// Runs the complete HDR+ / Super-Res RAW fusion pipeline on a burst of Bayer RAW frames.
    /// Uses factory-calibrated flat-linear CIRAWFilter DNG decoding (with ALL Apple Smart HDR /
    /// Deep Fusion / local tone mapping / sharpening disabled = 0.0) so BlackLevel, WhiteLevel,
    /// 2D Lens Shading (eliminating optical veil/glare), Bad Pixel Map, and Dual-Illuminant Color
    /// Matrix are 100% factory-exact on every iPhone lens — then runs our Metal HDR+ align & merge!
    public func processRawBurst(
        frames: [RawBurstFrame],
        tuning: LibPatcherConfig,
        zoomFactor: CGFloat,
        superResEnabled: Bool,
        whiteBalanceTempShift: Float,
        whiteBalanceTintShift: Float,
        progressHandler: (@Sendable (Double) -> Void)? = nil
    ) throws -> HDRPlusMergeResult {
        guard let refFrame = frames.first else {
            throw PixelPipelineError.emptyBurst
        }

        // Primary path: factory-calibrated flat-linear DNG decoding + exposure-normalized Metal RGB HDR+ merge
        if refFrame.rawDNGData != nil {
            if let calibratedResult = try? processCalibratedLinearDNGs(
                frames: frames,
                tuning: tuning,
                whiteBalanceTempShift: whiteBalanceTempShift,
                whiteBalanceTintShift: whiteBalanceTintShift,
                progressHandler: progressHandler
            ) {
                return calibratedResult
            }
        }

        let width = CVPixelBufferGetWidth(refFrame.pixelBuffer)
        let height = CVPixelBufferGetHeight(refFrame.pixelBuffer)
        let halfW = max(width / 2, 1)
        let halfH = max(height / 2, 1)

        // Load Metal kernels
        let linearizePSO     = try context.computePipeline(named: "bayer_linearize_to_planes")
        let downsamplePSO    = try context.computePipeline(named: "pyramid_downsample_4x")
        let alignPSO         = try context.computePipeline(named: "tile_align_coarse_to_fine")
        let mergePSO         = try context.computePipeline(named: "robust_temporal_merge_bayer")
        let normMergePSO     = try context.computePipeline(named: "normalize_merged_bayer")
        let superResPSO      = try context.computePipeline(named: "super_res_drizzle_accumulate")
        let normSuperResPSO  = try context.computePipeline(named: "normalize_super_res_rgb")
        let demosaicPSO      = try context.computePipeline(named: "demosaic_malvar_he_cutler")
        let denoisePSO       = try context.computePipeline(named: "pixel_chroma_luma_denoise")
        let colorSciencePSO  = try context.computePipeline(named: "pixel_color_matrix_realtone")

        // Stage 1: Upload and linearize reference frame + build 4-level alignment pyramid
        guard let refLinearTex = context.makeTexture(width: width, height: height, pixelFormat: .r32Float),
              let refHalfLuma  = context.makeTexture(width: halfW, height: halfH, pixelFormat: .r16Float),
              let accumSum     = context.makeTexture(width: width, height: height, pixelFormat: .r32Float),
              let accumWeight  = context.makeTexture(width: width, height: height, pixelFormat: .r32Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        guard let refUploadTex = uploadBayerTexture(from: refFrame.pixelBuffer) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        try encodeLinearize(
            rawTex: refUploadTex,
            linearOut: refLinearTex,
            halfLumaOut: refHalfLuma,
            frame: refFrame,
            relativeGain: 1.0,
            pso: linearizePSO
        )

        let refPyramid = try buildAlignmentPyramid(level0: refHalfLuma, downsamplePSO: downsamplePSO)

        // Seed accumulators with reference frame (weight = 1.0)
        try seedAccumulators(
            refLinear: refLinearTex,
            accumSum: accumSum,
            accumWeight: accumWeight
        )

        progressHandler?(0.15)

        // Decide whether to activate Sabre / Handheld Multi-Frame Super-Resolution
        let activateSuperRes = superResEnabled && zoomFactor >= 1.5 && frames.count >= 4 && width <= 4200
        let hrW = activateSuperRes ? min(width * 2, 6000) : width
        let hrH = activateSuperRes ? min(height * 2, 4500) : height

        var hrSumTex: MTLTexture?
        var hrWeightTex: MTLTexture?
        if activateSuperRes {
            hrSumTex = context.makeTexture(width: hrW, height: hrH, pixelFormat: .rgba32Float)
            hrWeightTex = context.makeTexture(width: hrW, height: hrH, pixelFormat: .rgba32Float)
        }

        // ISO-calibrated sensor noise model (shot noise alpha + read noise beta)
        let isoNorm = max(refFrame.iso / 100.0, 0.5)
        let noiseAlpha: Float = 0.00045 * isoNorm
        let noiseBeta: Float  = 0.000018 * isoNorm * isoNorm

        // Allocate reusable alternate frame buffers to keep iOS peak memory tightly bounded
        guard let altLinearTex = context.makeTexture(width: width, height: height, pixelFormat: .r32Float),
              let altHalfLuma  = context.makeTexture(width: halfW, height: halfH, pixelFormat: .r16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        let tileSize: UInt32 = 16
        let fineGridW = max((halfW + Int(tileSize) - 1) / Int(tileSize), 1)
        let fineGridH = max((halfH + Int(tileSize) - 1) / Int(tileSize), 1)

        // Stage 2 & 3: Align and robustly merge each alternate frame into the reference frame
        for idx in 1..<frames.count {
            let alt = frames[idx]
            guard let altUpload = uploadBayerTexture(from: alt.pixelBuffer) else { continue }

            let expRatio = Float(
                (refFrame.exposureDuration * Double(max(refFrame.iso, 1))) /
                max(alt.exposureDuration * Double(max(alt.iso, 1)), 1e-7)
            )
            let clampedGain = min(max(expRatio, 0.25), 8.0)

            // CRITICAL: normalize exposure BEFORE pyramid alignment so -EV and 0EV frames match brightness!
            try encodeLinearize(
                rawTex: altUpload,
                linearOut: altLinearTex,
                halfLumaOut: altHalfLuma,
                frame: alt,
                relativeGain: clampedGain,
                pso: linearizePSO
            )

            let altPyramid = try buildAlignmentPyramid(level0: altHalfLuma, downsamplePSO: downsamplePSO)
            let fineFlow = try runHierarchicalAlignment(
                refPyramid: refPyramid,
                altPyramid: altPyramid,
                tileSize: tileSize,
                alignPSO: alignPSO
            )

            if activateSuperRes, let hrSum = hrSumTex, let hrWgt = hrWeightTex {
                try encodeSuperResAccumulate(
                    altBayer: altLinearTex,
                    refBayer: refLinearTex,
                    flowGrid: fineFlow,
                    hrSum: hrSum,
                    hrWeight: hrWgt,
                    tileGrid: SIMD2<UInt32>(UInt32(fineGridW), UInt32(fineGridH)),
                    tileSize: tileSize,
                    cfaPattern: refFrame.cfaPattern,
                    noiseSigma: sqrt(noiseAlpha * 0.18 + noiseBeta),
                    sharpness: tuning.superResSharpness,
                    frameGain: 1.0,
                    zoomFactor: Float(zoomFactor),
                    pso: superResPSO
                )
            } else {
                try encodeTemporalMerge(
                    refBayer: refLinearTex,
                    altBayer: altLinearTex,
                    flowGrid: fineFlow,
                    accumSum: accumSum,
                    accumWeight: accumWeight,
                    tileGrid: SIMD2<UInt32>(UInt32(fineGridW), UInt32(fineGridH)),
                    tileSize: tileSize,
                    noiseAlpha: noiseAlpha,
                    noiseBeta: noiseBeta,
                    frameGain: 1.0,
                    pso: mergePSO
                )
            }

            let frac = 0.15 + 0.55 * (Double(idx) / Double(max(frames.count - 1, 1)))
            progressHandler?(frac)
        }

        // Stage 4: Finalize Merged Linear RGB (either Super-Res normalized or Demosaiced Bayer)
        let demosaicedTex: MTLTexture
        if activateSuperRes, let hrSum = hrSumTex, let hrWgt = hrWeightTex {
            guard let outHR = context.makeTexture(width: hrW, height: hrH, pixelFormat: .rgba16Float) else {
                throw PixelPipelineError.textureAllocationFailed
            }
            try encodeSimple3Tex(
                t0: hrSum, t1: hrWgt, t2: outHR,
                width: hrW, height: hrH,
                pso: normSuperResPSO
            )
            demosaicedTex = outHR
        } else {
            guard let mergedBayer = context.makeTexture(width: width, height: height, pixelFormat: .r32Float),
                  let rgbLinear   = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float) else {
                throw PixelPipelineError.textureAllocationFailed
            }
            try encodeSimple3Tex(
                t0: accumSum, t1: accumWeight, t2: mergedBayer,
                width: width, height: height,
                pso: normMergePSO
            )
            try encodeDemosaic(
                bayerIn: mergedBayer,
                rgbOut: rgbLinear,
                cfaPattern: refFrame.cfaPattern,
                pso: demosaicPSO
            )
            demosaicedTex = rgbLinear
        }

        progressHandler?(0.78)

        // Stage 4b: Grain-preserving YCbCr Chroma/Luma Bilateral Denoise
        let outW = demosaicedTex.width
        let outH = demosaicedTex.height
        guard let denoisedTex = context.makeTexture(width: outW, height: outH, pixelFormat: .rgba16Float),
              let colorGradedTex = context.makeTexture(width: outW, height: outH, pixelFormat: .rgba16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        // Effective post-merge noise drops by ~1/sqrt(N)
        let postMergeSigma = sqrt(noiseAlpha * 0.18 + noiseBeta) / sqrt(Float(max(frames.count, 1)))
        var denoiseParams = DenoiseParams(
            lumaStrength: tuning.lumaDenoise,
            chromaStrength: tuning.chromaDenoise,
            noiseSigma: max(postMergeSigma, 0.004),
            grainRestore: tuning.grainAmount
        )

        try encodeWithParams(
            inTex: demosaicedTex,
            outTex: denoisedTex,
            params: &denoiseParams,
            pso: denoisePSO
        )

        // Stage 5: Pixel Neutral AWB + Sensor Color Matrix + Real Tone Skin Science
        var adjustedWB = refFrame.wbGains
        // Apply user White Balance slider overrides cleanly on top of calibrated sensor WB
        adjustedWB.x *= (1.0 + whiteBalanceTempShift * 0.28 + whiteBalanceTintShift * 0.07)
        adjustedWB.y *= (1.0 - whiteBalanceTintShift * 0.12)
        adjustedWB.z *= (1.0 - whiteBalanceTempShift * 0.28 + whiteBalanceTintShift * 0.07)

        var colorParams = ColorScienceParams(
            wbGains: adjustedWB,
            ccmRow0: refFrame.colorMatrix.0,
            ccmRow1: refFrame.colorMatrix.1,
            ccmRow2: refFrame.colorMatrix.2,
            saturation: tuning.saturation,
            vibrance: tuning.vibrance,
            realToneStrength: tuning.realToneStrength,
            wbCoolBias: tuning.wbCoolBias
        )

        try encodeWithParams(
            inTex: denoisedTex,
            outTex: colorGradedTex,
            params: &colorParams,
            pso: colorSciencePSO
        )

        progressHandler?(0.90)

        let snrBoostDB = 10.0 * log10(Float(max(frames.count, 1)))
        return HDRPlusMergeResult(
            linearRGBTexture: colorGradedTex,
            mergedFrameCount: frames.count,
            usedSuperRes: activateSuperRes,
            estimatedSNRBoostDB: snrBoostDB,
            width: outW,
            height: outH
        )
    }

    /// Fast ZSL RGB path when processing pre-demosaiced BGRA/YUV ring-buffer bursts (Zero-Shutter-Lag mode)
    public func processZSLBurst(
        frames: [ZSLBufferedFrame],
        tuning: LibPatcherConfig,
        whiteBalanceTempShift: Float,
        whiteBalanceTintShift: Float
    ) throws -> HDRPlusMergeResult {
        guard let ref = frames.first else {
            throw PixelPipelineError.emptyBurst
        }
        let width = CVPixelBufferGetWidth(ref.pixelBuffer)
        let height = CVPixelBufferGetHeight(ref.pixelBuffer)

        guard let linearTex = uploadBGRAAsLinearFloat(from: ref.pixelBuffer) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        // Apply Pixel Color Science + Real Tone even on ZSL fast captures
        let colorPSO = try context.computePipeline(named: "pixel_color_matrix_realtone")
        guard let outTex = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        let wb = SIMD4<Float>(
            1.0 + whiteBalanceTempShift * 0.25 + whiteBalanceTintShift * 0.06,
            1.0 - whiteBalanceTintShift * 0.10,
            1.0 - whiteBalanceTempShift * 0.25 + whiteBalanceTintShift * 0.06,
            1.0
        )
        var params = ColorScienceParams(
            wbGains: wb,
            ccmRow0: SIMD4<Float>(1, 0, 0, 0),
            ccmRow1: SIMD4<Float>(0, 1, 0, 0),
            ccmRow2: SIMD4<Float>(0, 0, 1, 0),
            saturation: tuning.saturation,
            vibrance: tuning.vibrance,
            realToneStrength: tuning.realToneStrength,
            wbCoolBias: tuning.wbCoolBias
        )
        try encodeWithParams(inTex: linearTex, outTex: outTex, params: &params, pso: colorPSO)

        let snrDB = 10.0 * log10(Float(max(frames.count, 1)))
        return HDRPlusMergeResult(
            linearRGBTexture: outTex,
            mergedFrameCount: frames.count,
            usedSuperRes: false,
            estimatedSNRBoostDB: snrDB,
            width: width,
            height: height
        )
    }

    // MARK: - Private GPU Helpers

    private func uploadBayerTexture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }

        // Upload 16-bit integer Bayer plane as r16Unorm (Metal reads normalized [0, 1] float;
        // scale black/white levels accordingly inside RawCaptureEngine metadata parser)
        guard let tex = context.makeTexture(
            width: width,
            height: height,
            pixelFormat: .r16Unorm,
            usage: [.shaderRead],
            storageMode: .shared
        ) else {
            return nil
        }

        let region = MTLRegionMake2D(0, 0, width, height)
        tex.replace(region: region, mipmapLevel: 0, withBytes: baseAddr, bytesPerRow: bytesPerRow)
        return tex
    }

    private func uploadBGRAAsLinearFloat(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard let tex = context.makeTexture(
            width: width,
            height: height,
            pixelFormat: .rgba16Float,
            usage: [.shaderRead, .shaderWrite]
        ),
              let cmdBuf = context.commandQueue.makeCommandBuffer() else {
            return nil
        }

        let linearCS = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? CGColorSpaceCreateDeviceRGB()
        context.ciContext.render(
            ciImage,
            to: tex,
            commandBuffer: cmdBuf,
            bounds: CGRect(x: 0, y: 0, width: width, height: height),
            colorSpace: linearCS
        )
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        return tex
    }

    private func encodeLinearize(
        rawTex: MTLTexture,
        linearOut: MTLTexture,
        halfLumaOut: MTLTexture,
        frame: RawBurstFrame,
        relativeGain: Float,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        // Normalize black/white levels from 16-bit container range (65535.0)
        var params = BayerLinearizeParams(
            blackLevel: frame.blackLevel / 65535.0,
            whiteLevel: frame.whiteLevel / 65535.0,
            cfaPattern: frame.cfaPattern,
            lensShadingEdge: 0.14,
            exposureGain: relativeGain
        )
        enc.setTexture(rawTex, index: 0)
        enc.setTexture(linearOut, index: 1)
        enc.setTexture(halfLumaOut, index: 2)
        enc.setBytes(&params, length: MemoryLayout<BayerLinearizeParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: halfLumaOut.width, height: halfLumaOut.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func buildAlignmentPyramid(
        level0: MTLTexture,
        downsamplePSO: MTLComputePipelineState
    ) throws -> [MTLTexture] {
        var pyramid: [MTLTexture] = [level0]
        var cur = level0
        for _ in 0..<3 {
            let nextW = max(cur.width / 4, 16)
            let nextH = max(cur.height / 4, 16)
            guard let nextTex = context.makeTexture(width: nextW, height: nextH, pixelFormat: .r16Float),
                  let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.textureAllocationFailed
            }
            enc.setTexture(cur, index: 0)
            enc.setTexture(nextTex, index: 1)
            context.dispatch2D(encoder: enc, pipeline: downsamplePSO, width: nextW, height: nextH)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            pyramid.append(nextTex)
            cur = nextTex
        }
        return pyramid
    }

    private func runHierarchicalAlignment(
        refPyramid: [MTLTexture],
        altPyramid: [MTLTexture],
        tileSize: UInt32,
        alignPSO: MTLComputePipelineState
    ) throws -> MTLTexture {
        var parentFlow: MTLTexture?
        for level in stride(from: refPyramid.count - 1, through: 0, by: -1) {
            let refL = refPyramid[level]
            let altL = altPyramid[level]
            let gridW = max((refL.width + Int(tileSize) - 1) / Int(tileSize), 1)
            let gridH = max((refL.height + Int(tileSize) - 1) / Int(tileSize), 1)

            guard let flowOut = context.makeTexture(width: gridW, height: gridH, pixelFormat: .rgba32Float),
                  let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.textureAllocationFailed
            }

            var params = TileAlignParams(
                levelSize: SIMD2<UInt32>(UInt32(refL.width), UInt32(refL.height)),
                tileGridSize: SIMD2<UInt32>(UInt32(gridW), UInt32(gridH)),
                tileSize: tileSize,
                searchRadius: level == 0 ? 2 : 4,
                hasParentFlow: parentFlow == nil ? 0 : 1,
                parentScale: 4.0
            )
            enc.setTexture(refL, index: 0)
            enc.setTexture(altL, index: 1)
            enc.setTexture(parentFlow ?? flowOut, index: 2)
            enc.setTexture(flowOut, index: 3)
            enc.setBytes(&params, length: MemoryLayout<TileAlignParams>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: alignPSO, width: gridW, height: gridH)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            parentFlow = flowOut
        }
        guard let result = parentFlow else {
            throw PixelPipelineError.textureAllocationFailed
        }
        return result
    }

    private func seedAccumulators(
        refLinear: MTLTexture,
        accumSum: MTLTexture,
        accumWeight: MTLTexture
    ) throws {
        // Copy reference Bayer directly into accumSum and fill accumWeight = 1.0
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        blit.copy(
            from: refLinear, sourceSlice: 0, sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: refLinear.width, height: refLinear.height, depth: 1),
            to: accumSum, destinationSlice: 0, destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        // Fill accumWeight with 1.0 via a lightweight CPU-shared upload row or CIImage constant
        let ones = CIImage(color: CIColor(red: 1, green: 1, blue: 1, alpha: 1))
            .cropped(to: CGRect(x: 0, y: 0, width: accumWeight.width, height: accumWeight.height))
        if let cmd2 = context.commandQueue.makeCommandBuffer() {
            context.ciContext.render(
                ones,
                to: accumWeight,
                commandBuffer: cmd2,
                bounds: ones.extent,
                colorSpace: CGColorSpaceCreateDeviceGray()
            )
            cmd2.commit()
            cmd2.waitUntilCompleted()
        }
    }

    private func encodeTemporalMerge(
        refBayer: MTLTexture,
        altBayer: MTLTexture,
        flowGrid: MTLTexture,
        accumSum: MTLTexture,
        accumWeight: MTLTexture,
        tileGrid: SIMD2<UInt32>,
        tileSize: UInt32,
        noiseAlpha: Float,
        noiseBeta: Float,
        frameGain: Float,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        var params = TemporalMergeParams(
            tileGridSize: tileGrid,
            tileSize: tileSize,
            noiseAlpha: noiseAlpha,
            noiseBeta: noiseBeta,
            motionThreshold: 4.5,
            frameGain: frameGain,
            highlightWeight: 0.75
        )
        enc.setTexture(refBayer, index: 0)
        enc.setTexture(altBayer, index: 1)
        enc.setTexture(flowGrid, index: 2)
        enc.setTexture(accumSum, index: 3)
        enc.setTexture(accumWeight, index: 4)
        enc.setBytes(&params, length: MemoryLayout<TemporalMergeParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: refBayer.width, height: refBayer.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func encodeSuperResAccumulate(
        altBayer: MTLTexture,
        refBayer: MTLTexture,
        flowGrid: MTLTexture,
        hrSum: MTLTexture,
        hrWeight: MTLTexture,
        tileGrid: SIMD2<UInt32>,
        tileSize: UInt32,
        cfaPattern: UInt32,
        noiseSigma: Float,
        sharpness: Float,
        frameGain: Float,
        zoomFactor: Float,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        var params = SuperResParams(
            tileGridSize: tileGrid,
            tileSize: tileSize,
            cfaPattern: cfaPattern,
            noiseSigma: noiseSigma,
            sharpness: sharpness,
            frameGain: frameGain,
            zoomFactor: zoomFactor
        )
        enc.setTexture(altBayer, index: 0)
        enc.setTexture(refBayer, index: 1)
        enc.setTexture(flowGrid, index: 2)
        enc.setTexture(hrSum, index: 3)
        enc.setTexture(hrWeight, index: 4)
        enc.setBytes(&params, length: MemoryLayout<SuperResParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: hrSum.width, height: hrSum.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func encodeSimple3Tex(
        t0: MTLTexture,
        t1: MTLTexture,
        t2: MTLTexture,
        width: Int,
        height: Int,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        enc.setTexture(t0, index: 0)
        enc.setTexture(t1, index: 1)
        enc.setTexture(t2, index: 2)
        context.dispatch2D(encoder: enc, pipeline: pso, width: width, height: height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func encodeDemosaic(
        bayerIn: MTLTexture,
        rgbOut: MTLTexture,
        cfaPattern: UInt32,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        var params = DemosaicParams(cfaPattern: cfaPattern)
        enc.setTexture(bayerIn, index: 0)
        enc.setTexture(rgbOut, index: 1)
        enc.setBytes(&params, length: MemoryLayout<DemosaicParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: rgbOut.width, height: rgbOut.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func encodeWithParams<T>(
        inTex: MTLTexture,
        outTex: MTLTexture,
        params: inout T,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        enc.setTexture(inTex, index: 0)
        enc.setTexture(outTex, index: 1)
        enc.setBytes(&params, length: MemoryLayout<T>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: outTex.width, height: outTex.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    // MARK: - Factory-Calibrated Flat-Linear DNG Multi-Frame HDR+ Pipeline

    private func decodeFlatLinearDNG(_ dngData: Data, to targetTex: MTLTexture?) -> MTLTexture? {
        guard let rawFilter = CIRAWFilter(imageData: dngData, identifierHint: UTType.rawImage.identifier) else {
            return nil
        }
        // Disable ALL Apple Smart HDR / Deep Fusion / Local Tone Map / Oversharpening!
        // Keep ONLY Apple's exact factory sensor calibration (Black/White level, 2D Lens Shading,
        // Bad Pixel Map, Optical Demosaic, and Dual-Illuminant Color Matrix -> Linear Display P3).
        rawFilter.boostAmount = 0.0
        rawFilter.boostShadowAmount = 0.0
        rawFilter.localToneMapAmount = 0.0
        rawFilter.luminanceNoiseReductionAmount = 0.0
        rawFilter.colorNoiseReductionAmount = 0.35
        rawFilter.sharpnessAmount = 0.0
        rawFilter.detailAmount = 0.0
        rawFilter.contrastAmount = 0.0
        rawFilter.isGamutMappingEnabled = true
        rawFilter.isLensCorrectionEnabled = true
        rawFilter.orientation = .up

        guard var ciImg = rawFilter.outputImage else { return nil }
        let ext = ciImg.extent
        let w = max(Int(round(ext.width)), 1)
        let h = max(Int(round(ext.height)), 1)
        if ext.origin != .zero {
            ciImg = ciImg.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        }
        // Flip CIImage Y to Metal top-left origin so all downstream Metal kernels match pixel-for-pixel
        let metalOriented = ciImg.transformed(
            by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(h))
        )

        let dst: MTLTexture
        if let reuse = targetTex, reuse.width == w, reuse.height == h {
            dst = reuse
        } else if let allocated = context.makeTexture(width: w, height: h, pixelFormat: .rgba16Float) {
            dst = allocated
        } else {
            return nil
        }

        guard let cmd = context.commandQueue.makeCommandBuffer() else { return nil }
        let linearP3 = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? CGColorSpaceCreateDeviceRGB()
        context.ciContext.render(
            metalOriented,
            to: dst,
            commandBuffer: cmd,
            bounds: CGRect(x: 0, y: 0, width: w, height: h),
            colorSpace: linearP3
        )
        cmd.commit()
        cmd.waitUntilCompleted()
        return dst
    }

    private func processCalibratedLinearDNGs(
        frames: [RawBurstFrame],
        tuning: LibPatcherConfig,
        whiteBalanceTempShift: Float,
        whiteBalanceTintShift: Float,
        progressHandler: (@Sendable (Double) -> Void)?
    ) throws -> HDRPlusMergeResult {
        // Pick the 0 EV (brightest/cleanest shadow) frame as the HDR+ reference frame
        let refIdx = frames.indices.max(by: { frames[$0].evBias < frames[$1].evBias }) ?? 0
        let refFrame = frames[refIdx]
        guard let refDNG = refFrame.rawDNGData,
              let refRGBTex = decodeFlatLinearDNG(refDNG, to: nil) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        let width = refRGBTex.width
        let height = refRGBTex.height
        let halfW = max(width / 2, 1)
        let halfH = max(height / 2, 1)

        let rgbLumaPSO     = try context.computePipeline(named: "rgb_to_half_luma")
        let downsamplePSO  = try context.computePipeline(named: "pyramid_downsample_4x")
        let alignPSO       = try context.computePipeline(named: "tile_align_coarse_to_fine")
        let mergeRGBPSO    = try context.computePipeline(named: "robust_temporal_merge_rgb")
        let normRGBPSO     = try context.computePipeline(named: "normalize_merged_rgb")
        let colorSciencePSO = try context.computePipeline(named: "pixel_color_matrix_realtone")

        guard let refHalfLuma  = context.makeTexture(width: halfW, height: halfH, pixelFormat: .r16Float),
              let altHalfLuma  = context.makeTexture(width: halfW, height: halfH, pixelFormat: .r16Float),
              let altRGBTex    = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float),
              let accumSum     = context.makeTexture(width: width, height: height, pixelFormat: .rgba32Float),
              let accumWeight  = context.makeTexture(width: width, height: height, pixelFormat: .r32Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        try encodeRGBToHalfLuma(rgbIn: refRGBTex, halfLumaOut: refHalfLuma, gain: 1.0, pso: rgbLumaPSO)
        let refPyramid = try buildAlignmentPyramid(level0: refHalfLuma, downsamplePSO: downsamplePSO)

        // Seed accumSum = refRGBTex (converted via single-pass normalize seed) and accumWeight = 1.0
        try seedRGBAccumulators(refRGB: refRGBTex, accumSum: accumSum, accumWeight: accumWeight)
        progressHandler?(0.20)

        let isoNorm = max(refFrame.iso / 100.0, 0.5)
        let noiseAlpha: Float = 0.00032 * isoNorm
        let noiseBeta: Float  = 0.000012 * isoNorm * isoNorm

        let tileSize: UInt32 = 16
        let fineGridW = max((halfW + Int(tileSize) - 1) / Int(tileSize), 1)
        let fineGridH = max((halfH + Int(tileSize) - 1) / Int(tileSize), 1)

        var mergedCount = 1
        for (idx, alt) in frames.enumerated() where idx != refIdx {
            guard let altDNG = alt.rawDNGData,
                  let decodedAlt = decodeFlatLinearDNG(altDNG, to: altRGBTex) else { continue }

            let expRatio = Float(
                (refFrame.exposureDuration * Double(max(refFrame.iso, 1))) /
                max(alt.exposureDuration * Double(max(alt.iso, 1)), 1e-7)
            )
            let clampedGain = min(max(expRatio, 0.25), 8.0)

            // Exposure-normalized perceptual luma -> exact sub-pixel pyramid alignment across EV brackets!
            try encodeRGBToHalfLuma(rgbIn: decodedAlt, halfLumaOut: altHalfLuma, gain: clampedGain, pso: rgbLumaPSO)
            let altPyramid = try buildAlignmentPyramid(level0: altHalfLuma, downsamplePSO: downsamplePSO)
            let fineFlow = try runHierarchicalAlignment(
                refPyramid: refPyramid,
                altPyramid: altPyramid,
                tileSize: tileSize,
                alignPSO: alignPSO
            )

            try encodeTemporalMergeRGB(
                refRGB: refRGBTex,
                altRGB: decodedAlt,
                flowGrid: fineFlow,
                accumSum: accumSum,
                accumWeight: accumWeight,
                tileGrid: SIMD2<UInt32>(UInt32(fineGridW), UInt32(fineGridH)),
                tileSize: tileSize,
                noiseAlpha: noiseAlpha,
                noiseBeta: noiseBeta,
                frameGain: clampedGain,
                pso: mergeRGBPSO
            )

            mergedCount += 1
            let frac = 0.20 + 0.65 * (Double(mergedCount - 1) / Double(max(frames.count - 1, 1)))
            progressHandler?(frac)
        }

        guard let mergedRGB = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float),
              let gradedRGB = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        try encodeSimple3Tex(t0: accumSum, t1: accumWeight, t2: mergedRGB, width: width, height: height, pso: normRGBPSO)

        // Apply Pixel Neutral AWB + Real Tone Skin Science + Vibrance (Identity CCM because CIRAWFilter already applied exact factory CCM!)
        let userWB = SIMD4<Float>(
            1.0 + whiteBalanceTempShift * 0.25 + whiteBalanceTintShift * 0.06,
            1.0 - whiteBalanceTintShift * 0.10,
            1.0 - whiteBalanceTempShift * 0.25 + whiteBalanceTintShift * 0.06,
            1.0
        )
        var colorParams = ColorScienceParams(
            wbGains: userWB,
            ccmRow0: SIMD4<Float>(1, 0, 0, 0),
            ccmRow1: SIMD4<Float>(0, 1, 0, 0),
            ccmRow2: SIMD4<Float>(0, 0, 1, 0),
            saturation: tuning.saturation,
            vibrance: tuning.vibrance,
            realToneStrength: tuning.realToneStrength,
            wbCoolBias: tuning.wbCoolBias
        )
        try encodeWithParams(inTex: mergedRGB, outTex: gradedRGB, params: &colorParams, pso: colorSciencePSO)

        progressHandler?(0.92)
        let snrDB = 10.0 * log10(Float(max(mergedCount, 1)))
        return HDRPlusMergeResult(
            linearRGBTexture: gradedRGB,
            mergedFrameCount: mergedCount,
            usedSuperRes: false,
            estimatedSNRBoostDB: snrDB,
            width: width,
            height: height
        )
    }

    private func encodeRGBToHalfLuma(
        rgbIn: MTLTexture,
        halfLumaOut: MTLTexture,
        gain: Float,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        var g = gain
        enc.setTexture(rgbIn, index: 0)
        enc.setTexture(halfLumaOut, index: 1)
        enc.setBytes(&g, length: MemoryLayout<Float>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: halfLumaOut.width, height: halfLumaOut.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func seedRGBAccumulators(
        refRGB: MTLTexture,
        accumSum: MTLTexture,
        accumWeight: MTLTexture
    ) throws {
        let linearP3 = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? CGColorSpaceCreateDeviceRGB()
        guard let refCI = CIImage(mtlTexture: refRGB, options: [.colorSpace: linearP3]),
              let cmd = context.commandQueue.makeCommandBuffer() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        let bounds = CGRect(x: 0, y: 0, width: refRGB.width, height: refRGB.height)
        context.ciContext.render(refCI, to: accumSum, commandBuffer: cmd, bounds: bounds, colorSpace: linearP3)

        let ones = CIImage(color: CIColor(red: 1, green: 1, blue: 1, alpha: 1)).cropped(to: bounds)
        context.ciContext.render(ones, to: accumWeight, commandBuffer: cmd, bounds: bounds, colorSpace: CGColorSpaceCreateDeviceGray())
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func encodeTemporalMergeRGB(
        refRGB: MTLTexture,
        altRGB: MTLTexture,
        flowGrid: MTLTexture,
        accumSum: MTLTexture,
        accumWeight: MTLTexture,
        tileGrid: SIMD2<UInt32>,
        tileSize: UInt32,
        noiseAlpha: Float,
        noiseBeta: Float,
        frameGain: Float,
        pso: MTLComputePipelineState
    ) throws {
        guard let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.commandEncodingFailed
        }
        var params = TemporalMergeParams(
            tileGridSize: tileGrid,
            tileSize: tileSize,
            noiseAlpha: noiseAlpha,
            noiseBeta: noiseBeta,
            motionThreshold: 2.2, // Strict motion rejection -> crisp razor-sharp edges, zero ghosting!
            frameGain: frameGain,
            highlightWeight: 0.72
        )
        enc.setTexture(refRGB, index: 0)
        enc.setTexture(altRGB, index: 1)
        enc.setTexture(flowGrid, index: 2)
        enc.setTexture(accumSum, index: 3)
        enc.setTexture(accumWeight, index: 4)
        enc.setBytes(&params, length: MemoryLayout<TemporalMergeParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: pso, width: refRGB.width, height: refRGB.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }
}
