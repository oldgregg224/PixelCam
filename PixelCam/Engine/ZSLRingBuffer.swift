//
//  ZSLRingBuffer.swift
//  PixelCam
//
//  Zero-Shutter-Lag (ZSL) circular frame buffer inspired by Google HDR+ ZSL.
//  Deep-copies incoming frames into standalone CVPixelBuffers so AVFoundation's
//  internal CVPixelBufferPool is NEVER exhausted or stalled.
//

import AVFoundation
import CoreVideo
import Foundation

public struct ZSLBufferedFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    public let timestamp: CMTime
    public let iso: Float
    public let exposureDuration: Double
    public let sharpnessScore: Float
}

public final class ZSLRingBuffer: @unchecked Sendable {
    private let capacity: Int
    private var frames: [ZSLBufferedFrame] = []
    private let lock = NSLock()

    public init(capacity: Int = 6) {
        self.capacity = max(capacity, 3)
        self.frames.reserveCapacity(self.capacity)
    }

    public func append(
        pixelBuffer: CVPixelBuffer,
        timestamp: CMTime,
        iso: Float,
        exposureDuration: Double
    ) {
        // CRITICAL: Deep-copy the buffer so we NEVER retain buffers from
        // AVCaptureVideoDataOutput's small internal CVPixelBufferPool!
        guard let copiedBuffer = Self.copyPixelBuffer(pixelBuffer) else { return }
        let sharpness = Self.estimateCenterSharpness(pixelBuffer: copiedBuffer)
        let entry = ZSLBufferedFrame(
            pixelBuffer: copiedBuffer,
            timestamp: timestamp,
            iso: iso,
            exposureDuration: exposureDuration,
            sharpnessScore: sharpness
        )

        lock.lock()
        if frames.count >= capacity {
            frames.removeFirst()
        }
        frames.append(entry)
        lock.unlock()
    }

    /// Snapshots up to `count` most recent frames, placing the sharpest frame first as HDR+ reference.
    public func snapshotBurst(maxFrames count: Int) -> [ZSLBufferedFrame] {
        lock.lock()
        let slice = Array(frames.suffix(max(count, 1)))
        lock.unlock()

        guard slice.count > 1 else { return slice }
        let recentWindow = max(slice.count - 4, 0)
        var bestIdx = slice.count - 1
        var bestScore: Float = -1
        for i in recentWindow..<slice.count {
            if slice[i].sharpnessScore > bestScore {
                bestScore = slice[i].sharpnessScore
                bestIdx = i
            }
        }
        var ordered = slice
        let reference = ordered.remove(at: bestIdx)
        ordered.insert(reference, at: 0)
        return ordered
    }

    public func clear() {
        lock.lock()
        frames.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    /// Allocates an independent CVPixelBuffer copy so AVFoundation's pool buffer returns immediately.
    public static func copyPixelBuffer(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        let width = CVPixelBufferGetWidth(src)
        let height = CVPixelBufferGetHeight(src)
        let format = CVPixelBufferGetPixelFormatType(src)

        var dstOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            format,
            attrs as CFDictionary,
            &dstOpt
        )
        guard status == kCVReturnSuccess, let dst = dstOpt else { return nil }

        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(dst, [])
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
        }

        if CVPixelBufferIsPlanar(src) {
            let planes = CVPixelBufferGetPlaneCount(src)
            for p in 0..<planes {
                guard let sBase = CVPixelBufferGetBaseAddressOfPlane(src, p),
                      let dBase = CVPixelBufferGetBaseAddressOfPlane(dst, p) else { continue }
                let sBPR = CVPixelBufferGetBytesPerRowOfPlane(src, p)
                let dBPR = CVPixelBufferGetBytesPerRowOfPlane(dst, p)
                let pH = CVPixelBufferGetHeightOfPlane(src, p)
                let copyBytes = min(sBPR, dBPR)
                for row in 0..<pH {
                    memcpy(dBase.advanced(by: row * dBPR), sBase.advanced(by: row * sBPR), copyBytes)
                }
            }
        } else {
            guard let sBase = CVPixelBufferGetBaseAddress(src),
                  let dBase = CVPixelBufferGetBaseAddress(dst) else { return nil }
            let sBPR = CVPixelBufferGetBytesPerRow(src)
            let dBPR = CVPixelBufferGetBytesPerRow(dst)
            let copyBytes = min(sBPR, dBPR)
            for row in 0..<height {
                memcpy(dBase.advanced(by: row * dBPR), sBase.advanced(by: row * sBPR), copyBytes)
            }
        }

        return dst
    }

    /// Fast center-crop gradient magnitude sharpness metric on the Y plane (or BGRA luma)
    private static func estimateCenterSharpness(pixelBuffer: CVPixelBuffer) -> Float {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let isPlanar = CVPixelBufferIsPlanar(pixelBuffer)
        let width = isPlanar ? CVPixelBufferGetWidthOfPlane(pixelBuffer, 0) : CVPixelBufferGetWidth(pixelBuffer)
        let height = isPlanar ? CVPixelBufferGetHeightOfPlane(pixelBuffer, 0) : CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = isPlanar ? CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0) : CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let basePtr = isPlanar ? CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) : CVPixelBufferGetBaseAddress(pixelBuffer),
              width > 64, height > 64 else {
            return 0
        }

        let bytes = basePtr.assumingMemoryBound(to: UInt8.self)
        let pixelStride = isPlanar ? 1 : 4
        let startX = width / 3
        let endX = (width * 2) / 3
        let startY = height / 3
        let endY = (height * 2) / 3

        var gradAcc: Float = 0
        var samples: Int = 0
        let step = 8

        var y = startY
        while y < endY - step {
            let row0 = y * bytesPerRow
            let row1 = (y + step) * bytesPerRow
            var x = startX
            while x < endX - step {
                let c0 = Float(bytes[row0 + x * pixelStride])
                let cx = Float(bytes[row0 + (x + step) * pixelStride])
                let cy = Float(bytes[row1 + x * pixelStride])
                gradAcc += abs(cx - c0) + abs(cy - c0)
                samples += 1
                x += step
            }
            y += step
        }
        return samples > 0 ? gradAcc / Float(samples) : 0
    }
}
