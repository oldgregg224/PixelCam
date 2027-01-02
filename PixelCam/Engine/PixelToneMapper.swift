//
//  PixelToneMapper.swift
//  PixelCam
//
//  Implements the signature Google Pixel tone-mapping stage:
//    - Synthesizes highlight-preserving Short & shadow-lifted Long virtual exposures
//    - Runs a 6-level Multi-Scale Laplacian Pyramid Exposure Fusion in Metal
//      (Mertens / Burt-Adelson, per Hasinoff et al. HDR+ Section 6)
//    - Applies Pixel's deep shadow anchor, S-curve, halo-free micro-contrast,
//      subtle photographic grain, and generates a true ISO 21496-1 Ultra HDR Gain Map
//

import CoreGraphics
import Foundation
import Metal

public struct ToneMappedOutput {
    public let sdrTexture: MTLTexture
    public let gainMapTexture: MTLTexture
    public let sdrCGImage: CGImage
    public let gainMapCGImage: CGImage?
}

public final class PixelToneMapper: @unchecked Sendable {
    private let context: MetalContext

    public init(context: MetalContext) {
        self.context = context
    }

    public func renderPixelLook(
        linearHDRTexture: MTLTexture,
        tuning: LibPatcherConfig,
        brightnessSliderEV: Float,
        shadowSlider: Float,
        useDisplayP3: Bool,
        generateUltraHDRGainMap: Bool,
        exifOrientation: Int32 = 1
    ) throws -> ToneMappedOutput {
        let width = linearHDRTexture.width
        let height = linearHDRTexture.height

        let synthPSO    = try context.computePipeline(named: "exposure_fusion_synthetic_pair")
        let downPSO     = try context.computePipeline(named: "gaussian_downsample_2x_rgba")
        let basePSO     = try context.computePipeline(named: "laplacian_pyramid_base_blend")
        let fuseLevelPSO = try context.computePipeline(named: "laplacian_pyramid_fuse_level")
        let gradePSO    = try context.computePipeline(named: "pixel_filmic_grade_and_sharpen")

        guard let shortL0  = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float),
              let longL0   = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float),
              let weightL0 = context.makeTexture(width: width, height: height, pixelFormat: .rgba16Float) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        // Step 1: Synthesize Short (highlight-safe) & Long (shadow-lifted) virtual exposures + Mertens weights
        do {
            guard let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.commandEncodingFailed
            }
            var params = ExposureFusionParams(
                shortGain: 0.92,
                longGain: tuning.shadowLiftGain,
                shadowSlider: shadowSlider,
                brightnessSlider: brightnessSliderEV,
                contrastWeight: 0.35 + tuning.microContrast * 0.5,
                exposedWeight: 1.0,
                localToneStrength: tuning.localToneStrength,
                highlightCompress: 1.05
            )
            enc.setTexture(linearHDRTexture, index: 0)
            enc.setTexture(shortL0, index: 1)
            enc.setTexture(longL0, index: 2)
            enc.setTexture(weightL0, index: 3)
            enc.setBytes(&params, length: MemoryLayout<ExposureFusionParams>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: synthPSO, width: width, height: height)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        // Step 2: Build 6-level Gaussian pyramids for Short, Long, and Weight maps
        let pyramidDepth = computeOptimalPyramidLevels(width: width, height: height, maxLevels: 6)
        let shortPyr  = try buildRGBAPyramid(base: shortL0, levels: pyramidDepth, downPSO: downPSO)
        let longPyr   = try buildRGBAPyramid(base: longL0, levels: pyramidDepth, downPSO: downPSO)
        let weightPyr = try buildRGBAPyramid(base: weightL0, levels: pyramidDepth, downPSO: downPSO)

        // Step 3: Blend coarsest base level
        let topIdx = pyramidDepth - 1
        guard var fusedCurrent = context.makeTexture(
            width: shortPyr[topIdx].width,
            height: shortPyr[topIdx].height,
            pixelFormat: .rgba16Float
        ) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        do {
            guard let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.commandEncodingFailed
            }
            enc.setTexture(shortPyr[topIdx], index: 0)
            enc.setTexture(longPyr[topIdx], index: 1)
            enc.setTexture(weightPyr[topIdx], index: 2)
            enc.setTexture(fusedCurrent, index: 3)
            context.dispatch2D(
                encoder: enc,
                pipeline: basePSO,
                width: fusedCurrent.width,
                height: fusedCurrent.height
            )
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        // Step 4: Collapse Laplacian pyramid from coarsest back to full resolution
        for level in stride(from: topIdx - 1, through: 0, by: -1) {
            let fineW = shortPyr[level].width
            let fineH = shortPyr[level].height
            guard let fusedFine = context.makeTexture(width: fineW, height: fineH, pixelFormat: .rgba16Float),
                  let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.textureAllocationFailed
            }
            enc.setTexture(shortPyr[level], index: 0)
            enc.setTexture(shortPyr[level + 1], index: 1)
            enc.setTexture(longPyr[level], index: 2)
            enc.setTexture(longPyr[level + 1], index: 3)
            enc.setTexture(weightPyr[level], index: 4)
            enc.setTexture(fusedCurrent, index: 5)
            enc.setTexture(fusedFine, index: 6)
            context.dispatch2D(encoder: enc, pipeline: fuseLevelPSO, width: fineW, height: fineH)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            fusedCurrent = fusedFine
        }

        // Step 5: Pixel Signature S-Curve, Deep Shadow Anchor, Micro-Contrast, Halo-Free Sharpen & Gain Map
        guard let sdrTex = context.makeTexture(width: width, height: height, pixelFormat: .rgba8Unorm),
              let gainTex = context.makeTexture(width: width, height: height, pixelFormat: .r8Unorm) else {
            throw PixelPipelineError.textureAllocationFailed
        }

        do {
            guard let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.commandEncodingFailed
            }
            // Adjust black point slightly when the user drags the Pixel Shadows slider down/up
            let dynamicBlackPoint = max(tuning.blackPoint - shadowSlider * 0.015, 0.0)
            var gradeParams = PixelGradeParams(
                blackPoint: dynamicBlackPoint,
                sCurveStrength: tuning.sCurveStrength,
                microContrast: tuning.microContrast,
                sharpenAmount: tuning.sharpenAmount,
                sharpenThreshold: tuning.sharpenThreshold,
                hdrHeadroom: tuning.ultraHDRHeadroom,
                grainAmount: tuning.grainAmount,
                useDisplayP3: useDisplayP3 ? 1 : 0
            )
            enc.setTexture(fusedCurrent, index: 0)
            enc.setTexture(linearHDRTexture, index: 1)
            enc.setTexture(sdrTex, index: 2)
            enc.setTexture(gainTex, index: 3)
            enc.setBytes(&gradeParams, length: MemoryLayout<PixelGradeParams>.stride, index: 0)
            context.dispatch2D(encoder: enc, pipeline: gradePSO, width: width, height: height)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        let uprightSDRTex = context.makeOrientedTexture(
            from: sdrTex,
            exifOrientation: exifOrientation,
            useDisplayP3: useDisplayP3
        )
        guard let sdrCG = context.makeCGImage(
            from: sdrTex,
            useDisplayP3: useDisplayP3,
            exifOrientation: exifOrientation
        ) else {
            throw PixelPipelineError.commandEncodingFailed
        }
        let gainCG = generateUltraHDRGainMap
            ? context.makeGrayscaleGainMapCGImage(from: gainTex, exifOrientation: exifOrientation)
            : nil

        return ToneMappedOutput(
            sdrTexture: uprightSDRTex,
            gainMapTexture: gainTex,
            sdrCGImage: sdrCG,
            gainMapCGImage: gainCG
        )
    }

    // MARK: - Helpers

    private func computeOptimalPyramidLevels(width: Int, height: Int, maxLevels: Int) -> Int {
        var levels = 1
        var minDim = min(width, height)
        while levels < maxLevels && minDim >= 64 {
            minDim /= 2
            levels += 1
        }
        return levels
    }

    private func buildRGBAPyramid(
        base: MTLTexture,
        levels: Int,
        downPSO: MTLComputePipelineState
    ) throws -> [MTLTexture] {
        var result: [MTLTexture] = [base]
        var cur = base
        for _ in 1..<levels {
            let nw = max(cur.width / 2, 1)
            let nh = max(cur.height / 2, 1)
            guard let next = context.makeTexture(width: nw, height: nh, pixelFormat: .rgba16Float),
                  let cmd = context.commandQueue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw PixelPipelineError.textureAllocationFailed
            }
            enc.setTexture(cur, index: 0)
            enc.setTexture(next, index: 1)
            context.dispatch2D(encoder: enc, pipeline: downPSO, width: nw, height: nh)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            result.append(next)
            cur = next
        }
        return result
    }
}
