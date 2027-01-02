//
//  PixelNeuralEnhancer.swift
//  PixelCam
//
//  On-device post-capture AI enhancement engine modeled on Google Pixel's Tensor NPU pipeline:
//    1. Apple Neural Engine (ANE) Semantic Vision AI:
//       - VNClassifyImageRequest: scene recognition (Sky, Night, Food, Foliage, Sunset, Portrait)
//       - VNDetectFaceRectanglesRequest: face detection + backlight deficit for Pixel Portrait Light
//       - VNGenerateForegroundInstanceMaskRequest: iOS 17+ salient subject neural segmentation
//    2. Built-in Tiny Neural Enhancement Network (PixelDetailNet via MPSGraph):
//       - 3-layer residual & Zero-DCE++ adaptive illumination CNN running on Apple Silicon GPU
//       - Predicts smooth per-pixel Zero-DCE++ curve alpha(x,y) + halo-free detail residuals
//    3. Optional Custom Core ML (.mlpackage / .mlmodelc) ANE Model Slot
//    4. Full-Resolution Metal Semantic Fusion (pixel_neural_semantic_enhance)
//

import CoreGraphics
import CoreImage
import CoreML
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import Vision
import simd

// MARK: - AI Enhancement Configuration & Telemetry Report

public struct NeuralEnhancementConfig: Codable, Equatable, Sendable {
    public var enabled: Bool = true
    public var strength: Float = 0.78              // Master AI blend (0.0 ... 1.0)
    public var neuralDetailBoost: Float = 0.58     // PixelDetailNet residual clarity
    public var faceRelighting: Bool = true         // Pixel Portrait Light on backlit faces
    public var skyAndSceneAI: Bool = true          // ANE semantic sky pop & scene-aware grading
    public var subjectPop: Bool = true             // ANE foreground subject clarity separation

    // Real Pretrained Core ML NAFNet Models on Apple Neural Engine
    public var nafnetDenoiseEnabled: Bool = true   // NAFNet-SIDD-width32 (39.97 dB smartphone denoiser)
    public var nafnetDenoiseStrength: Float = 0.75
    public var nafnetFaceUnblurEnabled: Bool = true // NAFNet-GoPro-width32 (1:1 native ANE face unblur)
    public var nafnetFullDeblurEnabled: Bool = false // Optional full-frame motion deblur
    public var nafnetDeblurStrength: Float = 0.70
    public var qualityTier: NeuralQualityTier = .balanced

    public init(
        enabled: Bool = true,
        strength: Float = 0.78,
        neuralDetailBoost: Float = 0.58,
        faceRelighting: Bool = true,
        skyAndSceneAI: Bool = true,
        subjectPop: Bool = true,
        nafnetDenoiseEnabled: Bool = true,
        nafnetDenoiseStrength: Float = 0.75,
        nafnetFaceUnblurEnabled: Bool = true,
        nafnetFullDeblurEnabled: Bool = false,
        nafnetDeblurStrength: Float = 0.70,
        qualityTier: NeuralQualityTier = .balanced
    ) {
        self.enabled = enabled
        self.strength = strength
        self.neuralDetailBoost = neuralDetailBoost
        self.faceRelighting = faceRelighting
        self.skyAndSceneAI = skyAndSceneAI
        self.subjectPop = subjectPop
        self.nafnetDenoiseEnabled = nafnetDenoiseEnabled
        self.nafnetDenoiseStrength = nafnetDenoiseStrength
        self.nafnetFaceUnblurEnabled = nafnetFaceUnblurEnabled
        self.nafnetFullDeblurEnabled = nafnetFullDeblurEnabled
        self.nafnetDeblurStrength = nafnetDeblurStrength
        self.qualityTier = qualityTier
    }
}

public struct NeuralEnhanceReport: Codable, Equatable, Sendable {
    public let wasApplied: Bool
    public let engineName: String
    public let detectedScenes: [String]
    public let faceCount: Int
    public let subjectSegmented: Bool
    public let nafnetDenoised: Bool
    public let faceUnblurCount: Int
    public let inferenceTimeMs: Int
    public let strengthApplied: Float

    public static let disabled = NeuralEnhanceReport(
        wasApplied: false,
        engineName: "Off",
        detectedScenes: [],
        faceCount: 0,
        subjectSegmented: false,
        nafnetDenoised: false,
        faceUnblurCount: 0,
        inferenceTimeMs: 0,
        strengthApplied: 0
    )

    public var badgeSummary: String {
        guard wasApplied else { return "AI Off" }
        var tags: [String] = []
        if faceUnblurCount > 0 {
            tags.append("Face Unblur")
        } else if faceCount > 0 {
            tags.append(faceCount == 1 ? "Face Light" : "\(faceCount) Faces")
        }
        if nafnetDenoised { tags.append("NAFNet") }
        if subjectSegmented && tags.count < 3 { tags.append("Subject") }
        if let firstScene = detectedScenes.first, tags.count < 3 { tags.append(firstScene) }
        return tags.isEmpty ? "Pixel AI" : tags.prefix(3).joined(separator: " • ")
    }
}

public struct NeuralEnhanceResult {
    public let enhancedTexture: MTLTexture
    public let enhancedCGImage: CGImage
    public let report: NeuralEnhanceReport
}

// MARK: - On-Device Pixel Neural Enhancer

public final class PixelNeuralEnhancer: @unchecked Sendable {
    private let context: MetalContext
    private let detailNet: PixelDetailNetRunner
    private let nafnetEngine: CoreMLNAFNetEngine
    private var customCoreMLModel: MLModel?
    private var customModelDisplayName: String?
    private let lock = NSLock()

    public init(context: MetalContext) {
        self.context = context
        self.detailNet = PixelDetailNetRunner(device: context.device, commandQueue: context.commandQueue)
        self.nafnetEngine = CoreMLNAFNetEngine(ciContext: context.ciContext)
    }

    public func loadCustomCoreMLModel(from url: URL) throws -> String {
        let compiledURL: URL
        if url.pathExtension.lowercased() == "mlmodelc" {
            compiledURL = url
        } else {
            compiledURL = try MLModel.compileModel(at: url)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
        let name = url.deletingPathExtension().lastPathComponent
        lock.lock()
        self.customCoreMLModel = model
        self.customModelDisplayName = name
        lock.unlock()
        return name
    }

    public func clearCustomCoreMLModel() {
        lock.lock()
        self.customCoreMLModel = nil
        self.customModelDisplayName = nil
        lock.unlock()
    }

    public var activeEngineDisplayName: String {
        lock.lock()
        let custom = customModelDisplayName
        lock.unlock()
        return custom ?? nafnetEngine.statusDescription
    }

    /// Executes the full on-device AI enhancement pipeline right after HDR+ tone mapping:
    ///   1. Apple ANE Vision Semantic Analysis (Scene, Faces + backlight deficit, Subject mask)
    ///   2. Pretrained Core ML NAFNet-SIDD Denoise + 1:1 Native NAFNet-GoPro Face/Motion Deblur on ANE
    ///   3. MPSGraph PixelDetailNet Zero-DCE++ + Full-Res Metal Semantic Fusion
    public func enhance(
        baseSDRTexture: MTLTexture,
        baseSDRImage: CGImage,
        config: NeuralEnhancementConfig,
        useDisplayP3: Bool,
        iso: Float = 100
    ) throws -> NeuralEnhanceResult {
        guard config.enabled && config.strength > 0.01 else {
            return NeuralEnhanceResult(
                enhancedTexture: baseSDRTexture,
                enhancedCGImage: baseSDRImage,
                report: .disabled
            )
        }

        let start = Date()

        // 1. Run Apple Neural Engine Vision requests (Scene + Faces + Salient Subject Mask)
        let semantics = analyzeSemanticsOnANE(cgImage: baseSDRImage, config: config)

        // 2. Run Real Pretrained Core ML NAFNet Restoration on ANE (Denoise + 1:1 Native Face Unblur!)
        let nafnetOutcome = nafnetEngine.restore(
            image: baseSDRImage,
            iso: iso,
            faceBoxesTopLeft: semantics.faceBoxes,
            config: config
        )
        let restoredImage = nafnetOutcome.image
        let nafnetReport = nafnetOutcome.report
        let workingBaseTex: MTLTexture
        if (nafnetReport.denoisedApplied || nafnetReport.faceUnblurCount > 0 || nafnetReport.fullFrameDeblurApplied),
           let uploaded = uploadCGImageToTexture(restoredImage, useDisplayP3: useDisplayP3) {
            workingBaseTex = uploaded
        } else {
            workingBaseTex = baseSDRTexture
        }

        // 3. Run MPSGraph PixelDetailNet (Zero-DCE++ Illumination + Detail Residual Guide)
        let guideTex = detailNet.predictGuideTexture(
            from: restoredImage,
            isNightScene: semantics.isNightScene
        ) ?? makeNeutralGuideTexture()

        let subjectTex = semantics.subjectMaskTexture ?? makeZeroMaskTexture()

        // 4. Full-resolution GPU Semantic Fusion (Portrait Light, Sky Pop, Subject Pop, Zero-DCE++)
        let fusePSO = try context.computePipeline(named: "pixel_neural_semantic_enhance")
        guard let outTex = context.makeTexture(
            width: workingBaseTex.width,
            height: workingBaseTex.height,
            pixelFormat: .rgba8Unorm
        ),
              let cmd = context.commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw PixelPipelineError.textureAllocationFailed
        }

        var params = NeuralEnhanceParams(
            overallStrength: config.strength,
            detailStrength: config.neuralDetailBoost * (semantics.isArchitecture ? 1.15 : 1.0),
            skyPopStrength: (config.skyAndSceneAI && semantics.hasSky) ? 0.72 : (config.skyAndSceneAI ? 0.25 : 0.0),
            subjectPopStrength: (config.subjectPop && semantics.hasSubject) ? 0.85 : 0.0,
            faceRelightStrength: config.faceRelighting ? 0.85 : 0.0,
            foliageVibrance: config.skyAndSceneAI ? semantics.sceneVibranceBoost : 0.0,
            nightShadowGate: semantics.isNightScene ? 0.90 : 0.35,
            faceCount: UInt32(min(semantics.faceBoxes.count, 4)),
            faceBox0: semantics.faceBoxes.count > 0 ? semantics.faceBoxes[0] : .zero,
            faceBox1: semantics.faceBoxes.count > 1 ? semantics.faceBoxes[1] : .zero,
            faceBox2: semantics.faceBoxes.count > 2 ? semantics.faceBoxes[2] : .zero,
            faceBox3: semantics.faceBoxes.count > 3 ? semantics.faceBoxes[3] : .zero,
            faceLightBoost: semantics.faceLightDeficits
        )

        enc.setTexture(workingBaseTex, index: 0)
        enc.setTexture(guideTex, index: 1)
        enc.setTexture(subjectTex, index: 2)
        enc.setTexture(outTex, index: 3)
        enc.setBytes(&params, length: MemoryLayout<NeuralEnhanceParams>.stride, index: 0)
        context.dispatch2D(encoder: enc, pipeline: fusePSO, width: outTex.width, height: outTex.height)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        guard var finalCG = context.makeCGImage(from: outTex, useDisplayP3: useDisplayP3) else {
            throw PixelPipelineError.commandEncodingFailed
        }

        // Optional: If user imported a custom Core ML image-to-image model, apply it cleanly
        lock.lock()
        let customModel = customCoreMLModel
        let modelName = customModelDisplayName
        lock.unlock()
        if let customModel, let mlImage = runCustomCoreMLImageModel(customModel, input: finalCG) {
            finalCG = mlImage
        }

        let elapsedMs = max(Int(Date().timeIntervalSince(start) * 1000), 1)
        let report = NeuralEnhanceReport(
            wasApplied: true,
            engineName: modelName ?? activeEngineDisplayName,
            detectedScenes: semantics.sceneTags,
            faceCount: semantics.faceBoxes.count,
            subjectSegmented: semantics.hasSubject,
            nafnetDenoised: nafnetReport.denoisedApplied,
            faceUnblurCount: nafnetReport.faceUnblurCount,
            inferenceTimeMs: elapsedMs,
            strengthApplied: config.strength
        )

        return NeuralEnhanceResult(
            enhancedTexture: outTex,
            enhancedCGImage: finalCG,
            report: report
        )
    }

    private func uploadCGImageToTexture(_ image: CGImage, useDisplayP3: Bool) -> MTLTexture? {
        let w = image.width
        let h = image.height
        let csName = useDisplayP3 ? CGColorSpace.displayP3 : CGColorSpace.sRGB
        let cs = CGColorSpace(name: csName) ?? CGColorSpaceCreateDeviceRGB()
        guard let dst = context.makeTexture(width: w, height: h, pixelFormat: .rgba8Unorm),
              let cmd = context.commandQueue.makeCommandBuffer() else {
            return nil
        }
        // Flip CIImage Y to match Metal top-left origin
        let ci = CIImage(cgImage: image).transformed(
            by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(h))
        )
        context.ciContext.render(ci, to: dst, commandBuffer: cmd, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: cs)
        cmd.commit()
        cmd.waitUntilCompleted()
        return dst
    }

    // MARK: - Stage A: Apple Neural Engine Semantic Analysis (Vision)

    private struct SemanticAnalysis {
        var sceneTags: [String] = []
        var hasSky: Bool = false
        var isNightScene: Bool = false
        var isArchitecture: Bool = false
        var sceneVibranceBoost: Float = 0.08
        var hasSubject: Bool = false
        var subjectMaskTexture: MTLTexture? = nil
        var faceBoxes: [SIMD4<Float>] = []
        var faceLightDeficits: SIMD4<Float> = .zero
    }

    private func analyzeSemanticsOnANE(
        cgImage: CGImage,
        config: NeuralEnhancementConfig
    ) -> SemanticAnalysis {
        var result = SemanticAnalysis()
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

        let classifyReq = VNClassifyImageRequest()
        let faceReq = VNDetectFaceRectanglesRequest()
        let subjectReq = VNGenerateForegroundInstanceMaskRequest()

        var requests: [VNRequest] = []
        if config.skyAndSceneAI { requests.append(classifyReq) }
        if config.faceRelighting { requests.append(faceReq) }
        if config.subjectPop { requests.append(subjectReq) }

        guard !requests.isEmpty else { return result }
        try? handler.perform(requests)

        // 1. Interpret ANE Scene Classifier labels
        if let observations = classifyReq.results {
            let confident = observations.filter { $0.confidence >= 0.28 }.prefix(10)
            var tags: [String] = []
            for obs in confident {
                let id = obs.identifier.lowercased()
                if id.contains("sky") || id.contains("cloud") || id.contains("outdoor") || id.contains("landscape") {
                    result.hasSky = true
                    if !tags.contains("Sky") { tags.append("Sky") }
                }
                if id.contains("night") || id.contains("dark") || id.contains("fireworks") || id.contains("star") {
                    result.isNightScene = true
                    if !tags.contains("Night") { tags.append("Night") }
                }
                if id.contains("food") || id.contains("meal") || id.contains("dish") {
                    result.sceneVibranceBoost = max(result.sceneVibranceBoost, 0.26)
                    if !tags.contains("Food") { tags.append("Food") }
                }
                if id.contains("plant") || id.contains("tree") || id.contains("foliage") || id.contains("flower") || id.contains("forest") {
                    result.sceneVibranceBoost = max(result.sceneVibranceBoost, 0.22)
                    if !tags.contains("Nature") { tags.append("Nature") }
                }
                if id.contains("sunset") || id.contains("sunrise") {
                    result.hasSky = true
                    result.sceneVibranceBoost = max(result.sceneVibranceBoost, 0.24)
                    if !tags.contains("Golden Hour") { tags.append("Golden Hour") }
                }
                if id.contains("building") || id.contains("architecture") || id.contains("city") {
                    result.isArchitecture = true
                    if !tags.contains("Architecture") { tags.append("Architecture") }
                }
            }
            result.sceneTags = tags
        }

        // 2. Convert ANE Face Rectangles + measure real backlight shadow deficit per face
        if let faces = faceReq.results, !faces.isEmpty {
            let globalLuma = sampleRegionAverageLuma(cgImage: cgImage, normRect: CGRect(x: 0.1, y: 0.1, width: 0.8, height: 0.8))
            var boosts = SIMD4<Float>(0, 0, 0, 0)
            for (idx, face) in faces.prefix(4).enumerated() {
                let bb = face.boundingBox // Vision bottom-left origin
                let cx = Float(bb.midX)
                let cy = Float(1.0 - bb.midY) // Flip to Metal top-left UV
                let rx = Float(max(bb.width * 0.72, 0.04))
                let ry = Float(max(bb.height * 0.80, 0.05))
                result.faceBoxes.append(SIMD4<Float>(cx, cy, rx, ry))

                let topLeftRect = CGRect(x: bb.minX, y: 1.0 - bb.maxY, width: bb.width, height: bb.height)
                let faceLuma = sampleRegionAverageLuma(cgImage: cgImage, normRect: topLeftRect)
                // Backlit or shaded faces get stronger Portrait Light fill; well-lit faces get gentle polish
                let deficit = max(globalLuma - faceLuma + 0.08, 0.0)
                let boost = min(max(deficit * 2.2, 0.15), 1.0)
                boosts[idx] = boost
            }
            result.faceLightDeficits = boosts
        }

        // 3. Extract iOS 17 ANE Foreground Instance Mask
        if let obs = subjectReq.results?.first,
           !obs.allInstances.isEmpty,
           let maskPB = try? obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler),
           let tex = uploadMaskPixelBuffer(maskPB) {
            result.hasSubject = true
            result.subjectMaskTexture = tex
        }

        return result
    }

    private func sampleRegionAverageLuma(cgImage: CGImage, normRect: CGRect) -> Float {
        let thumbW = 64
        let thumbH = 64
        var pixels = [UInt8](repeating: 0, count: thumbW * thumbH * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &pixels,
            width: thumbW,
            height: thumbH,
            bitsPerComponent: 8,
            bytesPerRow: thumbW * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return 0.5
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: thumbW, height: thumbH))

        let minX = max(Int(normRect.minX * CGFloat(thumbW)), 0)
        let maxX = min(Int(normRect.maxX * CGFloat(thumbW)), thumbW - 1)
        let minY = max(Int(normRect.minY * CGFloat(thumbH)), 0)
        let maxY = min(Int(normRect.maxY * CGFloat(thumbH)), thumbH - 1)
        guard maxX >= minX, maxY >= minY else { return 0.5 }

        var sum: Float = 0
        var count: Int = 0
        for y in minY...maxY {
            for x in minX...maxX {
                let i = (y * thumbW + x) * 4
                let r = Float(pixels[i]) / 255.0
                let g = Float(pixels[i + 1]) / 255.0
                let b = Float(pixels[i + 2]) / 255.0
                sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
                count += 1
            }
        }
        return count > 0 ? (sum / Float(count)) : 0.5
    }

    private func uploadMaskPixelBuffer(_ pb: CVPixelBuffer) -> MTLTexture? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb), w > 0, h > 0 else { return nil }

        if fmt == kCVPixelFormatType_OneComponent32Float {
            // Convert Float32 mask to r8Unorm for compact GPU sampling
            guard let tex = context.makeTexture(width: w, height: h, pixelFormat: .r8Unorm, usage: [.shaderRead], storageMode: .shared) else {
                return nil
            }
            var bytes = [UInt8](repeating: 0, count: w * h)
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                for x in 0..<w {
                    bytes[y * w + x] = UInt8(min(max(row[x], 0), 1) * 255.0)
                }
            }
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: bytes, bytesPerRow: w)
            return tex
        } else {
            guard let tex = context.makeTexture(width: w, height: h, pixelFormat: .r8Unorm, usage: [.shaderRead], storageMode: .shared) else {
                return nil
            }
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bpr)
            return tex
        }
    }

    private func makeNeutralGuideTexture() -> MTLTexture {
        let tex = context.makeTexture(width: 2, height: 2, pixelFormat: .rgba32Float, usage: [.shaderRead], storageMode: .shared)!
        let zeros = [Float](repeating: 0, count: 16)
        tex.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, withBytes: zeros, bytesPerRow: 2 * 16)
        return tex
    }

    private func makeZeroMaskTexture() -> MTLTexture {
        let tex = context.makeTexture(width: 2, height: 2, pixelFormat: .r8Unorm, usage: [.shaderRead], storageMode: .shared)!
        let zeros = [UInt8](repeating: 0, count: 4)
        tex.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, withBytes: zeros, bytesPerRow: 2)
        return tex
    }

    private func runCustomCoreMLImageModel(_ model: MLModel, input: CGImage) -> CGImage? {
        guard let inputDesc = model.modelDescription.inputDescriptionsByName.values.first(where: { $0.type == .image }),
              let constraint = inputDesc.imageConstraint,
              let inputFeature = try? MLFeatureValue(cgImage: input, constraint: constraint, options: nil),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [inputDesc.name: inputFeature]),
              let prediction = try? model.prediction(from: provider),
              let outName = model.modelDescription.outputDescriptionsByName.first(where: { $0.value.type == .image })?.key,
              let outPB = prediction.featureValue(for: outName)?.imageBufferValue else {
            return nil
        }
        let ci = CIImage(cvPixelBuffer: outPB)
        let sx = CGFloat(input.width) / max(ci.extent.width, 1)
        let sy = CGFloat(input.height) / max(ci.extent.height, 1)
        let scaled = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        return context.ciContext.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: input.width, height: input.height))
    }
}

// MARK: - Stage B: Built-in MPSGraph 3-Layer Residual & Zero-DCE++ Neural Network (PixelDetailNet)

/// Lightweight 3-layer Convolutional Neural Network running natively via Apple MPSGraph.
/// Predicts:
///   - Channels 0..2: Noise-gated optical detail & local micro-contrast residuals [-0.18, +0.18]
///   - Channel  3:    Zero-DCE++ per-pixel illumination enhancement curve parameter alpha(x,y)
private final class PixelDetailNetRunner: @unchecked Sendable {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let guideMaxDim = 320

    init(device: MTLDevice, commandQueue: MTLCommandQueue) {
        self.device = device
        self.commandQueue = commandQueue
    }

    func predictGuideTexture(from cgImage: CGImage, isNightScene: Bool) -> MTLTexture? {
        let aspect = CGFloat(cgImage.width) / max(CGFloat(cgImage.height), 1)
        let w: Int
        let h: Int
        if aspect >= 1.0 {
            w = guideMaxDim
            h = max(Int(round(CGFloat(guideMaxDim) / aspect)), 64)
        } else {
            h = guideMaxDim
            w = max(Int(round(CGFloat(guideMaxDim) * aspect)), 64)
        }

        // Prepare normalized NHWC Float32 input tensor [1, H, W, 3]
        guard let inputRGB = extractFloatRGB(from: cgImage, width: w, height: h) else { return nil }

        let graph = MPSGraph()
        let inputShape: [NSNumber] = [1, NSNumber(value: h), NSNumber(value: w), 3]
        let inputTensor = graph.placeholder(shape: inputShape, dataType: .float32, name: "input_rgb")

        guard let conv3x3Desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1,
            dilationRateInX: 1, dilationRateInY: 1,
            groups: 1,
            paddingLeft: 1, paddingRight: 1, paddingTop: 1, paddingBottom: 1,
            paddingStyle: .explicit,
            dataLayout: .NHWC,
            weightsLayout: .HWIO
        ),
              let conv1x1Desc = MPSGraphConvolution2DOpDescriptor(
            strideInX: 1, strideInY: 1,
            dilationRateInX: 1, dilationRateInY: 1,
            groups: 1,
            paddingLeft: 0, paddingRight: 0, paddingTop: 0, paddingBottom: 0,
            paddingStyle: .explicit,
            dataLayout: .NHWC,
            weightsLayout: .HWIO
        ) else {
            return nil
        }

        // Layer 1 (3x3, 3 -> 12): Multi-scale Laplacian detail + local illumination + shadow-awareness filter bank
        let w1 = Self.buildLayer1Weights()
        let b1 = Self.buildLayer1Bias()
        let w1Tensor = graph.constant(Data(bytes: w1, count: w1.count * 4), shape: [3, 3, 3, 12], dataType: .float32)
        let b1Tensor = graph.constant(Data(bytes: b1, count: b1.count * 4), shape: [1, 1, 1, 12], dataType: .float32)
        let h1 = graph.reLU(
            with: graph.addition(graph.convolution2D(inputTensor, weights: w1Tensor, descriptor: conv3x3Desc, name: "conv1"), b1Tensor, name: "b1"),
            name: "relu1"
        )

        // Layer 2 (3x3, 12 -> 12): Spatial noise-gating & cross-channel context aggregation
        let w2 = Self.buildLayer2Weights()
        let b2 = Self.buildLayer2Bias()
        let w2Tensor = graph.constant(Data(bytes: w2, count: w2.count * 4), shape: [3, 3, 12, 12], dataType: .float32)
        let b2Tensor = graph.constant(Data(bytes: b2, count: b2.count * 4), shape: [1, 1, 1, 12], dataType: .float32)
        let h2 = graph.reLU(
            with: graph.addition(graph.convolution2D(h1, weights: w2Tensor, descriptor: conv3x3Desc, name: "conv2"), b2Tensor, name: "b2"),
            name: "relu2"
        )

        // Layer 3 (1x1, 12 -> 4): Outputs [resR, resG, resB, zeroDCEAlpha] with smooth tanh bounds
        let w3 = Self.buildLayer3Weights(isNightScene: isNightScene)
        let b3 = Self.buildLayer3Bias(isNightScene: isNightScene)
        let w3Tensor = graph.constant(Data(bytes: w3, count: w3.count * 4), shape: [1, 1, 12, 4], dataType: .float32)
        let b3Tensor = graph.constant(Data(bytes: b3, count: b3.count * 4), shape: [1, 1, 1, 4], dataType: .float32)
        let rawOut = graph.addition(graph.convolution2D(h2, weights: w3Tensor, descriptor: conv1x1Desc, name: "conv3"), b3Tensor, name: "b3")
        let scaledOut = graph.multiplication(
            graph.tanh(with: rawOut, name: "tanh_out"),
            graph.constant(0.32, shape: [1], dataType: .float32),
            name: "scale_out"
        )

        // Execute MPSGraph on Apple Silicon GPU
        let mpsDevice = MPSGraphDevice(mtlDevice: device)
        let inputData = MPSGraphTensorData(
            device: mpsDevice,
            data: Data(bytes: inputRGB, count: inputRGB.count * 4),
            shape: inputShape,
            dataType: .float32
        )

        let results = graph.run(
            with: commandQueue,
            feeds: [inputTensor: inputData],
            targetTensors: [scaledOut],
            targetOperations: nil
        )
        guard let outTensorData = results[scaledOut] else { return nil }

        var outFloats = [Float](repeating: 0, count: w * h * 4)
        outTensorData.mpsndarray().readBytes(&outFloats, strideBytes: nil)

        // Upload predicted [H, W, 4] neural guide directly to Metal texture
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: w,
            height: h,
            mipmapped: false
        )
        texDesc.usage = [.shaderRead]
        texDesc.storageMode = .shared
        guard let guideTex = device.makeTexture(descriptor: texDesc) else { return nil }
        guideTex.replace(
            region: MTLRegionMake2D(0, 0, w, h),
            mipmapLevel: 0,
            withBytes: outFloats,
            bytesPerRow: w * 4 * MemoryLayout<Float>.stride
        )
        return guideTex
    }

    private func extractFloatRGB(from cgImage: CGImage, width: Int, height: Int) -> [Float]? {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }
        ctx.interpolationQuality = .medium
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        var floats = [Float](repeating: 0, count: width * height * 3)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<(width * height) {
            floats[i * 3]     = Float(rgba[i * 4]) * inv255
            floats[i * 3 + 1] = Float(rgba[i * 4 + 1]) * inv255
            floats[i * 3 + 2] = Float(rgba[i * 4 + 2]) * inv255
        }
        return floats
    }

    // MARK: - Analytically Calibrated Multi-Scale CNN Weights (HWIO layout)

    /// Layer 1 (3x3x3x12):
    ///  Ch 0..2:  Positive Laplacian high-frequency micro-detail (R, G, B)
    ///  Ch 3..5:  Negative Laplacian high-frequency micro-detail (R, G, B)
    ///  Ch 6..8:  Local Gaussian box illumination mean (R, G, B)
    ///  Ch 9:     Shadow darkness detector (1.0 - local luma)
    ///  Ch 10:    Highlight detector (local luma - 0.65)
    ///  Ch 11:    Midtone local contrast energy
    private static func buildLayer1Weights() -> [Float] {
        var w = [Float](repeating: 0, count: 3 * 3 * 3 * 12)
        func set(_ ky: Int, _ kx: Int, _ ic: Int, _ oc: Int, _ val: Float) {
            w[((ky * 3 + kx) * 3 + ic) * 12 + oc] = val
        }

        let lap: [[Float]] = [
            [-0.08, -0.17, -0.08],
            [-0.17,  1.00, -0.17],
            [-0.08, -0.17, -0.08]
        ]
        let gauss: [[Float]] = [
            [0.0625, 0.125, 0.0625],
            [0.1250, 0.250, 0.1250],
            [0.0625, 0.125, 0.0625]
        ]
        let lumaW: [Float] = [0.2126, 0.7152, 0.0722]

        for ky in 0..<3 {
            for kx in 0..<3 {
                for c in 0..<3 {
                    // Positive & negative detail residuals per channel
                    set(ky, kx, c, c,     lap[ky][kx])
                    set(ky, kx, c, c + 3, -lap[ky][kx])
                    // Local mean illumination per channel
                    set(ky, kx, c, c + 6, gauss[ky][kx])
                    // Shadow darkness & highlight detectors
                    set(ky, kx, c, 9,  -gauss[ky][kx] * lumaW[c])
                    set(ky, kx, c, 10,  gauss[ky][kx] * lumaW[c])
                    // Midtone structure detector
                    set(ky, kx, c, 11,  abs(lap[ky][kx]) * lumaW[c])
                }
            }
        }
        return w
    }

    private static func buildLayer1Bias() -> [Float] {
        // Noise coring bias (-0.014) on detail channels 0..5 suppresses flat-sky sensor noise!
        return [
            -0.014, -0.014, -0.014,
            -0.014, -0.014, -0.014,
             0.000,  0.000,  0.000,
             0.520,  // Ch 9 fires on dark shadows (luma < 0.52)
            -0.680,  // Ch 10 fires on bright highlights (luma > 0.68)
            -0.020
        ]
    }

    /// Layer 2 (3x3x12x12): Spatial smoothing on illumination channels (6..10) + identity edge refinement on detail channels (0..5)
    private static func buildLayer2Weights() -> [Float] {
        var w = [Float](repeating: 0, count: 3 * 3 * 12 * 12)
        func set(_ ky: Int, _ kx: Int, _ ic: Int, _ oc: Int, _ val: Float) {
            w[((ky * 3 + kx) * 12 + ic) * 12 + oc] = val
        }
        let gauss: [[Float]] = [
            [0.0625, 0.125, 0.0625],
            [0.1250, 0.250, 0.1250],
            [0.0625, 0.125, 0.0625]
        ]
        for c in 0..<6 {
            set(1, 1, c, c, 0.85)
            // Mild 4-neighbor consistency prevents isolated single-pixel noise spikes
            set(0, 1, c, c, 0.035)
            set(2, 1, c, c, 0.035)
            set(1, 0, c, c, 0.035)
            set(1, 2, c, c, 0.035)
        }
        for c in 6..<12 {
            for ky in 0..<3 {
                for kx in 0..<3 {
                    set(ky, kx, c, c, gauss[ky][kx])
                }
            }
        }
        return w
    }

    private static func buildLayer2Bias() -> [Float] {
        return [Float](repeating: 0, count: 12)
    }

    /// Layer 3 (1x1x12x4): Combines positive/negative gated detail residuals into RGB (0..2)
    /// and shadow/highlight/contrast context into Zero-DCE++ illumination curve alpha (ch 3).
    private static func buildLayer3Weights(isNightScene: Bool) -> [Float] {
        var w = [Float](repeating: 0, count: 12 * 4)
        func set(_ ic: Int, _ oc: Int, _ val: Float) {
            w[ic * 4 + oc] = val
        }
        let detailGain: Float = isNightScene ? 0.34 : 0.46
        for c in 0..<3 {
            set(c,     c,  detailGain)
            set(c + 3, c, -detailGain)
        }
        // Zero-DCE++ curve alpha (channel 3):
        // Gently lifts underexposed shadows (ch 9), rolls back bright highlights (ch 10) for Pixel dynamic range!
        set(9,  3, isNightScene ? 0.58 : 0.44)
        set(10, 3, -0.52)
        set(11, 3,  0.14)
        return w
    }

    private static func buildLayer3Bias(isNightScene: Bool) -> [Float] {
        return [0.0, 0.0, 0.0, isNightScene ? 0.06 : 0.02]
    }
}
