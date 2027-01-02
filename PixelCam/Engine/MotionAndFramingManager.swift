//
//  MotionAndFramingManager.swift
//  PixelCam
//
//  CoreMotion framing assistant replicating Pixel Camera's iconic dual-axis
//  horizon leveler, top-down flat-lay "+" alignment crosshair, and tripod
//  gyroscope stability detector for automatic Astrophotography activation.
//

import CoreMotion
import Foundation
import UIKit

@MainActor
public final class MotionAndFramingManager: ObservableObject {
    /// Horizon roll angle in degrees (-180 ... 180; 0 = perfectly level)
    @Published public private(set) var rollDegrees: Double = 0
    /// Pitch tilt in degrees (0 = vertical upright, ±90 = pointing straight down/up)
    @Published public private(set) var pitchDegrees: Double = 0
    /// True when phone is held almost flat (document / food top-down shot)
    @Published public private(set) var isTopDownMode: Bool = false
    /// Normalized offset (-1...1) of top-down floating crosshair relative to center
    @Published public private(set) var flatLayOffset: CGPoint = .zero
    /// True when horizon or flat-lay is aligned within ±1.2°
    @Published public private(set) var isLevelAligned: Bool = false
    /// True when device has been rock-steady on a tripod/surface for >= 3.0 seconds
    @Published public private(set) var isTripodStable: Bool = false
    /// Current gyroscope angular speed (rad/s)
    @Published public private(set) var motionMagnitude: Double = 0
    /// Gravity-derived AVFoundation videoRotationAngle (90 = portrait, 0 = landscape-left, 180 = landscape-right, 270 = upside-down)
    @Published public private(set) var captureRotationAngle: CGFloat = 90

    /// Equivalent EXIF orientation for sensor-native back camera Bayer RAW frames
    public var backRawExifOrientation: Int32 {
        switch Int(captureRotationAngle) {
        case 0:   return 1 // .up (landscape left, volume buttons up)
        case 180: return 3 // .down (landscape right)
        case 270: return 8 // .left (upside down portrait)
        default:  return 6 // .right (normal upright portrait)
        }
    }

    private let motionManager = CMMotionManager()
    private var stableStartTime: Date?
    private var wasAligned = false
    private let haptic = UISelectionFeedbackGenerator()

    public init() {}

    public func start() {
        guard motionManager.isDeviceMotionAvailable, !motionManager.isDeviceMotionActive else { return }
        haptic.prepare()
        motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
        motionManager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let motion else { return }
            Task { @MainActor [weak self] in
                self?.process(motion)
            }
        }
    }

    public func stop() {
        if motionManager.isDeviceMotionActive {
            motionManager.stopDeviceMotionUpdates()
        }
        stableStartTime = nil
        isTripodStable = false
    }

    private func process(_ motion: CMDeviceMotion) {
        let g = motion.gravity
        let rot = motion.rotationRate

        // 0. Determine physical camera orientation from gravity (ignores Portrait Orientation Lock!)
        if abs(g.z) < 0.80 {
            if abs(g.x) > abs(g.y) + 0.15 {
                // Landscape: g.x < 0 means top of phone points left (landscape-left, 0° sensor-native)
                captureRotationAngle = g.x < 0 ? 0 : 180
            } else if abs(g.y) > abs(g.x) + 0.15 {
                // Portrait: g.y < 0 means upright portrait (90°)
                captureRotationAngle = g.y < 0 ? 90 : 270
            }
        }

        // 1. Horizon roll & pitch calculation
        let rollRad = atan2(g.x, -g.y)
        var rollDeg = rollRad * 180.0 / .pi
        // Snap nearest 90° orientation so landscape shots also level around 0°
        let nearestRightAngle = (rollDeg / 90.0).rounded() * 90.0
        rollDeg -= nearestRightAngle

        let pitchDeg = asin(max(min(g.z, 1.0), -1.0)) * 180.0 / .pi

        // Low-pass filter for buttery Pixel-like level indicator movement
        self.rollDegrees = self.rollDegrees * 0.72 + rollDeg * 0.28
        self.pitchDegrees = self.pitchDegrees * 0.72 + pitchDeg * 0.28

        let topDown = abs(g.z) > 0.86
        self.isTopDownMode = topDown

        let aligned: Bool
        if topDown {
            let offsetX = max(min(g.x * 3.5, 1.0), -1.0)
            let offsetY = max(min(-g.y * 3.5, 1.0), -1.0)
            self.flatLayOffset = CGPoint(x: offsetX, y: offsetY)
            aligned = hypot(g.x, g.y) < 0.025
        } else {
            self.flatLayOffset = .zero
            aligned = abs(self.rollDegrees) < 1.15
        }

        if aligned && !wasAligned {
            haptic.selectionChanged()
        }
        wasAligned = aligned
        self.isLevelAligned = aligned

        // 2. Tripod stability detection (triggers Pixel Astrophotography badge in Night Sight)
        let angularSpeed = sqrt(rot.x * rot.x + rot.y * rot.y + rot.z * rot.z)
        self.motionMagnitude = self.motionMagnitude * 0.8 + angularSpeed * 0.2

        if angularSpeed < 0.018 {
            if stableStartTime == nil {
                stableStartTime = Date()
            } else if let start = stableStartTime, Date().timeIntervalSince(start) >= 3.0 {
                self.isTripodStable = true
            }
        } else {
            stableStartTime = nil
            self.isTripodStable = false
        }
    }
}
