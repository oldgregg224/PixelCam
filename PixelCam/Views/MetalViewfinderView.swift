//
//  MetalViewfinderView.swift
//  PixelCam
//
//  Real-time 60fps Metal viewfinder (MTKView) rendering the live camera stream
//  through PixelPipelineShaders.metal's live_viewfinder_pixel_preview fragment shader:
//   - Double-buffered private GPU blit releases AVFoundation CVPixelBuffers immediately
//     (zero CVPixelBufferPool exhaustion, zero texture-cache stalls)
//   - Live Brightness, Shadows & White Balance slider feedback
//   - Active Pixel Look contrast/saturation preview
//   - Pro Focus Peaking edge overlay & Highlight Clipping Zebras
//

import CoreVideo
import Metal
import MetalKit
import SwiftUI
import simd

public final class MetalViewfinderRenderer: NSObject, MTKViewDelegate, @unchecked Sendable {
    private let context: MetalContext
    private var renderPipeline: MTLRenderPipelineState?
    private var previewTextureCache: CVMetalTextureCache?

    // Double-buffered private GPU textures so camera CVPixelBuffers are NEVER retained
    private var ringTextures: [MTLTexture?] = [nil, nil]
    private var frontIndex: Int = 0
    private var hasValidFrame: Bool = false
    private let lock = NSLock()
    private let uploadLock = NSLock()
    private let startTime = CACurrentMediaTime()

    private var params = ViewfinderPreviewParams(
        exposureBias: 0,
        shadowAdjust: 0,
        whiteBalanceTemp: 0,
        whiteBalanceTint: 0,
        contrastBoost: 0.5,
        saturationBoost: 1.05,
        showFocusPeaking: 0,
        showZebras: 0,
        peakingColorAndTime: SIMD4<Float>(0.99, 0.84, 0.39, 0.0)
    )

    public init?(context: MetalContext) {
        self.context = context
        super.init()
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, context.device, nil, &cache)
        self.previewTextureCache = cache
        self.renderPipeline = try? context.makeRenderPipeline(
            vertexName: "viewfinder_fullscreen_vertex",
            fragmentName: "live_viewfinder_pixel_preview",
            pixelFormat: .bgra8Unorm
        )
    }

    public func updateParams(_ newParams: ViewfinderPreviewParams) {
        lock.lock()
        self.params = newParams
        lock.unlock()
    }

    /// Called directly from AVFoundation's videoOutputQueue (no MainActor hop).
    /// Blits the incoming camera frame into an off-pool private Metal texture and
    /// immediately returns the CVPixelBuffer to AVFoundation's buffer pool.
    public func updateCameraFrame(_ pixelBuffer: CVPixelBuffer) {
        uploadLock.lock()
        defer { uploadLock.unlock() }

        guard let cache = previewTextureCache else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else { return }

        var cvTexOpt: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexOpt
        )
        guard status == kCVReturnSuccess,
              let cvTex = cvTexOpt,
              let srcTex = CVMetalTextureGetTexture(cvTex) else {
            CVMetalTextureCacheFlush(cache, 0)
            return
        }

        // Pick the back buffer that draw(in:) is NOT currently reading
        lock.lock()
        let writeIdx = 1 - frontIndex
        var dstTex = ringTextures[writeIdx]
        lock.unlock()

        if dstTex == nil || dstTex!.width != width || dstTex!.height != height {
            dstTex = context.makeTexture(
                width: width,
                height: height,
                pixelFormat: .bgra8Unorm,
                usage: [.shaderRead],
                storageMode: .private
            )
            lock.lock()
            ringTextures[writeIdx] = dstTex
            lock.unlock()
        }

        guard let targetTex = dstTex,
              let cmdBuf = context.commandQueue.makeCommandBuffer(),
              let blit = cmdBuf.makeBlitCommandEncoder() else {
            CVMetalTextureCacheFlush(cache, 0)
            return
        }

        blit.copy(
            from: srcTex,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: targetTex,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()

        // Retain cvTex only until the ~0.2ms GPU blit finishes, then swap frontIndex atomically
        cmdBuf.addCompletedHandler { [weak self] _ in
            _ = cvTex // keeps underlying IOSurface valid solely for the duration of the GPU copy
            guard let self else { return }
            self.lock.lock()
            self.frontIndex = writeIdx
            self.hasValidFrame = true
            self.lock.unlock()
        }
        cmdBuf.commit()

        // Flush cache every frame so released CVMetalTextures return to the pool immediately
        CVMetalTextureCacheFlush(cache, 0)
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    public func draw(in view: MTKView) {
        guard let pipeline = renderPipeline,
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmdBuf = context.commandQueue.makeCommandBuffer() else {
            return
        }

        lock.lock()
        let tex = hasValidFrame ? ringTextures[frontIndex] : nil
        var localParams = params
        lock.unlock()

        localParams.peakingColorAndTime.w = Float(CACurrentMediaTime() - startTime)

        guard let encoder = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }
        if let tex {
            encoder.setRenderPipelineState(pipeline)
            encoder.setFragmentTexture(tex, index: 0)
            encoder.setFragmentBytes(&localParams, length: MemoryLayout<ViewfinderPreviewParams>.stride, index: 0)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }
        encoder.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

public struct MetalViewfinderView: UIViewRepresentable {
    @ObservedObject var viewModel: PixelCameraViewModel

    public func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    public func makeUIView(context: Context) -> MTKView {
        let mtkView = MTKView()
        mtkView.backgroundColor = .black
        mtkView.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        mtkView.framebufferOnly = true
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.contentMode = .scaleAspectFill

        if let metalCtx = MetalContext.shared,
           let renderer = MetalViewfinderRenderer(context: metalCtx) {
            mtkView.device = metalCtx.device
            mtkView.delegate = renderer
            context.coordinator.renderer = renderer
            viewModel.attachPreviewRenderer(renderer)
        }
        return mtkView
    }

    public func updateUIView(_ uiView: MTKView, context: Context) {
        if uiView.isPaused {
            uiView.isPaused = false
        }
        if let renderer = context.coordinator.renderer {
            viewModel.attachPreviewRenderer(renderer)
        }
        viewModel.syncLivePreviewParams()
    }

    public final class Coordinator {
        var renderer: MetalViewfinderRenderer?
    }
}
