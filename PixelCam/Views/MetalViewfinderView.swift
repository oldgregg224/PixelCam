//
//  MetalViewfinderView.swift
//  PixelCam
//
//  Real-time 60fps Metal viewfinder (MTKView) rendering the live camera stream
//  through PixelPipelineShaders.metal's live_viewfinder_pixel_preview fragment shader:
//   - Live Brightness, Shadows & White Balance slider feedback
//   - Active Pixel Look contrast/saturation preview
//   - Pro Focus Peaking edge overlay & Highlight Clipping Zebras
//

import CoreVideo
import Metal
import MetalKit
import SwiftUI
import simd

public final class MetalViewfinderRenderer: NSObject, MTKViewDelegate {
    private let context: MetalContext
    private var renderPipeline: MTLRenderPipelineState?
    private var currentTexture: MTLTexture?
    private let lock = NSLock()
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

    public func updateCameraFrame(_ pixelBuffer: CVPixelBuffer) {
        guard let cache = context.textureCache else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        var cvTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTex
        )
        if status == kCVReturnSuccess, let cvTex, let metalTex = CVMetalTextureGetTexture(cvTex) {
            lock.lock()
            self.currentTexture = metalTex
            lock.unlock()
        }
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
        let tex = currentTexture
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
        mtkView.preferredFramesPerSecond = 60
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.contentMode = .scaleAspectFill

        if let metalCtx = MetalContext.shared,
           let renderer = MetalViewfinderRenderer(context: metalCtx) {
            mtkView.device = metalCtx.device
            mtkView.delegate = renderer
            context.coordinator.renderer = renderer
            Task { @MainActor in
                viewModel.previewRenderer = renderer
                viewModel.syncLivePreviewParams()
            }
        }
        return mtkView
    }

    public func updateUIView(_ uiView: MTKView, context: Context) {
        viewModel.syncLivePreviewParams()
    }

    public final class Coordinator {
        var renderer: MetalViewfinderRenderer?
    }
}
