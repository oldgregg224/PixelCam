//
//  MetalContext.swift
//  PixelCam
//
//  Shared GPU context, Metal shader pipeline state cache, texture factory,
//  and exact ABI-aligned Swift uniform structs mirroring PixelPipelineShaders.metal.
//

import CoreImage
import CoreVideo
import Foundation
import Metal
import simd

// MARK: - ABI-Aligned Metal Uniform Structs

public struct BayerLinearizeParams {
    var blackLevel: SIMD4<Float>
    var whiteLevel: Float
    var cfaPattern: UInt32
    var lensShadingEdge: Float
    var exposureGain: Float
}

public struct TileAlignParams {
    var levelSize: SIMD2<UInt32>
    var tileGridSize: SIMD2<UInt32>
    var tileSize: UInt32
    var searchRadius: Int32
    var hasParentFlow: UInt32
    var parentScale: Float
}

public struct TemporalMergeParams {
    var tileGridSize: SIMD2<UInt32>
    var tileSize: UInt32
    var noiseAlpha: Float
    var noiseBeta: Float
    var motionThreshold: Float
    var frameGain: Float
    var highlightWeight: Float
}

public struct SuperResParams {
    var tileGridSize: SIMD2<UInt32>
    var tileSize: UInt32
    var cfaPattern: UInt32
    var noiseSigma: Float
    var sharpness: Float
    var frameGain: Float
    var zoomFactor: Float
}

public struct DemosaicParams {
    var cfaPattern: UInt32
}

public struct DenoiseParams {
    var lumaStrength: Float
    var chromaStrength: Float
    var noiseSigma: Float
    var grainRestore: Float
}

public struct ColorScienceParams {
    var wbGains: SIMD4<Float>
    var ccmRow0: SIMD4<Float>
    var ccmRow1: SIMD4<Float>
    var ccmRow2: SIMD4<Float>
    var saturation: Float
    var vibrance: Float
    var realToneStrength: Float
    var wbCoolBias: Float
}

public struct ExposureFusionParams {
    var shortGain: Float
    var longGain: Float
    var shadowSlider: Float
    var brightnessSlider: Float
    var contrastWeight: Float
    var exposedWeight: Float
    var localToneStrength: Float
    var highlightCompress: Float
}

public struct PixelGradeParams {
    var blackPoint: Float
    var sCurveStrength: Float
    var microContrast: Float
    var sharpenAmount: Float
    var sharpenThreshold: Float
    var hdrHeadroom: Float
    var grainAmount: Float
    var useDisplayP3: UInt32
}

public struct PortraitBokehParams {
    var focusDisparity: Float
    var maxBlurRadius: Float
    var apertureScale: Float
    var specularBoost: Float
    var relightStrength: Float
    var sampleCount: UInt32
}

public struct ViewfinderPreviewParams {
    var exposureBias: Float
    var shadowAdjust: Float
    var whiteBalanceTemp: Float
    var whiteBalanceTint: Float
    var contrastBoost: Float
    var saturationBoost: Float
    var showFocusPeaking: UInt32
    var showZebras: UInt32
    var peakingColorAndTime: SIMD4<Float>
}

public struct NeuralEnhanceParams {
    var overallStrength: Float
    var detailStrength: Float
    var skyPopStrength: Float
    var subjectPopStrength: Float
    var faceRelightStrength: Float
    var foliageVibrance: Float
    var nightShadowGate: Float
    var faceCount: UInt32
    var faceBox0: SIMD4<Float>
    var faceBox1: SIMD4<Float>
    var faceBox2: SIMD4<Float>
    var faceBox3: SIMD4<Float>
    var faceLightBoost: SIMD4<Float>
}

// MARK: - Shared Metal Context

public final class MetalContext: @unchecked Sendable {
    public static let shared: MetalContext? = MetalContext()

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let library: MTLLibrary
    public let ciContext: CIContext
    public var textureCache: CVMetalTextureCache?

    private var computeStates: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()

    public init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else {
            return nil
        }

        self.device = device
        self.commandQueue = commandQueue
        self.library = library
        self.ciContext = CIContext(
            mtlDevice: device,
            options: [
                .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) as Any,
                .cacheIntermediates: false
            ]
        )

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache
    }

    public func computePipeline(named name: String) throws -> MTLComputePipelineState {
        lock.lock()
        if let cached = computeStates[name] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        guard let fn = library.makeFunction(name: name) else {
            throw NSError(
                domain: "PixelCam.MetalContext",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Metal kernel '\(name)' not found in default library"]
            )
        }
        let state = try device.makeComputePipelineState(function: fn)

        lock.lock()
        computeStates[name] = state
        lock.unlock()
        return state
    }

    public func makeRenderPipeline(
        vertexName: String,
        fragmentName: String,
        pixelFormat: MTLPixelFormat = .bgra8Unorm
    ) throws -> MTLRenderPipelineState {
        guard let vfn = library.makeFunction(name: vertexName),
              let ffn = library.makeFunction(name: fragmentName) else {
            throw NSError(
                domain: "PixelCam.MetalContext",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "Metal vertex/fragment shader missing"]
            )
        }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vfn
        desc.fragmentFunction = ffn
        desc.colorAttachments[0].pixelFormat = pixelFormat
        return try device.makeRenderPipelineState(descriptor: desc)
    }

    public func makeTexture(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat,
        usage: MTLTextureUsage = [.shaderRead, .shaderWrite],
        storageMode: MTLStorageMode = .private
    ) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: max(width, 1),
            height: max(height, 1),
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = storageMode
        return device.makeTexture(descriptor: desc)
    }

    public func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        encoder.setComputePipelineState(pipeline)
        let w = min(pipeline.threadExecutionWidth, 16)
        let h = max(min(pipeline.maxTotalThreadsPerThreadgroup / w, 16), 1)
        let tgSize = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(width: max(width, 1), height: max(height, 1), depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
    }

    /// Converts an RGBA16Float or RGBA8Unorm Metal texture into an upright CGImage in Display P3 or sRGB
    public func makeCGImage(
        from texture: MTLTexture,
        useDisplayP3: Bool = true,
        exifOrientation: Int32 = 1
    ) -> CGImage? {
        let csName = useDisplayP3 ? CGColorSpace.displayP3 : CGColorSpace.sRGB
        let cs = CGColorSpace(name: csName) ?? CGColorSpaceCreateDeviceRGB()
        guard let ciImg = CIImage(
            mtlTexture: texture,
            options: [.colorSpace: cs]
        ) else {
            return nil
        }
        // Metal textures have top-left origin whereas CIImage expects bottom-left
        var oriented = ciImg.transformed(
            by: CGAffineTransform(scaleX: 1, y: -1)
                .translatedBy(x: 0, y: -CGFloat(texture.height))
        )
        if exifOrientation != 1 {
            oriented = oriented.oriented(forExifOrientation: exifOrientation)
            let ext = oriented.extent
            oriented = oriented.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        }
        return ciContext.createCGImage(
            oriented,
            from: CGRect(x: 0, y: 0, width: oriented.extent.width, height: oriented.extent.height),
            format: .RGBA8,
            colorSpace: cs
        )
    }

    /// Rotates a Metal RGBA8Unorm texture into an upright Metal texture matching exifOrientation
    public func makeOrientedTexture(
        from texture: MTLTexture,
        exifOrientation: Int32,
        useDisplayP3: Bool = true
    ) -> MTLTexture {
        guard exifOrientation != 1 else { return texture }
        let csName = useDisplayP3 ? CGColorSpace.displayP3 : CGColorSpace.sRGB
        let cs = CGColorSpace(name: csName) ?? CGColorSpaceCreateDeviceRGB()
        guard let ciImg = CIImage(mtlTexture: texture, options: [.colorSpace: cs]) else {
            return texture
        }
        var oriented = ciImg.transformed(
            by: CGAffineTransform(scaleX: 1, y: -1)
                .translatedBy(x: 0, y: -CGFloat(texture.height))
        ).oriented(forExifOrientation: exifOrientation)
        let ext = oriented.extent
        oriented = oriented.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        // Flip back to Metal top-left origin before rendering into MTLTexture
        let metalAligned = oriented.transformed(
            by: CGAffineTransform(scaleX: 1, y: -1)
                .translatedBy(x: 0, y: -ext.height)
        )

        let outW = max(Int(round(ext.width)), 1)
        let outH = max(Int(round(ext.height)), 1)
        guard let dst = makeTexture(width: outW, height: outH, pixelFormat: texture.pixelFormat),
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            return texture
        }
        ciContext.render(
            metalAligned,
            to: dst,
            commandBuffer: cmdBuf,
            bounds: CGRect(x: 0, y: 0, width: outW, height: outH),
            colorSpace: cs
        )
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        return dst
    }

    /// Converts a grayscale gain map texture into an upright linear single-channel CGImage for ISO 21496-1 Ultra HDR
    public func makeGrayscaleGainMapCGImage(
        from texture: MTLTexture,
        exifOrientation: Int32 = 1
    ) -> CGImage? {
        let grayCS = CGColorSpace(name: CGColorSpace.linearGray) ?? CGColorSpaceCreateDeviceGray()
        guard let ciImg = CIImage(
            mtlTexture: texture,
            options: [.colorSpace: grayCS]
        ) else {
            return nil
        }
        var oriented = ciImg.transformed(
            by: CGAffineTransform(scaleX: 1, y: -1)
                .translatedBy(x: 0, y: -CGFloat(texture.height))
        )
        if exifOrientation != 1 {
            oriented = oriented.oriented(forExifOrientation: exifOrientation)
            let ext = oriented.extent
            oriented = oriented.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        }
        return ciContext.createCGImage(
            oriented,
            from: CGRect(x: 0, y: 0, width: oriented.extent.width, height: oriented.extent.height),
            format: .L8,
            colorSpace: grayCS
        )
    }
}
