//
//  PixelDesignSystem.swift
//  PixelCam
//
//  Exact Google Pixel Camera 9.x / Material You Dark Tonal design tokens,
//  haptic helpers, and reusable Material 3 pill styling.
//

import SwiftUI
import UIKit

public enum PixelTheme {
    // Material You Dark Tonal Surfaces (Google Pixel Camera 9/10)
    public static let canvasBlack       = Color.black
    public static let surfaceLowest     = Color(red: 0.07, green: 0.075, blue: 0.085)  // #121316
    public static let surfaceLow        = Color(red: 0.11, green: 0.115, blue: 0.13)   // #1C1D21
    public static let surfaceContainer  = Color(red: 0.15, green: 0.16,  blue: 0.18)   // #26292E
    public static let surfaceHigh       = Color(red: 0.20, green: 0.21,  blue: 0.24)   // #33363D
    public static let surfacePillGlass  = Color(red: 0.10, green: 0.11,  blue: 0.125).opacity(0.84)

    // Material You Dynamic Sky Accent (Default Pixel Camera Blue)
    public static let accentPrimary     = Color(red: 0.66, green: 0.78,  blue: 0.98)   // #A8C7FA
    public static let accentContainer   = Color(red: 0.00, green: 0.29,  blue: 0.47)   // #004A77
    public static let onAccentContainer = Color(red: 0.83, green: 0.89,  blue: 0.99)   // #D3E3FD

    // Pixel Signature Status Accents
    public static let pixelGold         = Color(red: 0.99, green: 0.84,  blue: 0.39)   // #FCD663 (Night Sight / Level / Astro)
    public static let pixelRecordRed    = Color(red: 0.92, green: 0.26,  blue: 0.21)   // #EA4335
    public static let pixelGreen        = Color(red: 0.51, green: 0.79,  blue: 0.58)   // #81C995

    // Typography Colors
    public static let onSurface         = Color(red: 0.91, green: 0.92,  blue: 0.95)   // #E8EAED
    public static let onSurfaceVariant  = Color(red: 0.66, green: 0.68,  blue: 0.72)   // #A8ADB8
    public static let outlineSubtle     = Color.white.opacity(0.10)

    // Typography Helpers (Google Sans geometric feel via SwiftUI system fonts)
    public static func titleFont(_ size: CGFloat = 20, weight: Font.Weight = .semibold) -> Font {
        .system(size: size, weight: weight, design: .rounded)
    }

    public static func labelFont(_ size: CGFloat = 13, weight: Font.Weight = .medium) -> Font {
        .system(size: size, weight: weight, design: .rounded)
    }

    public static func monoTelemetryFont(_ size: CGFloat = 11) -> Font {
        .system(size: size, weight: .semibold, design: .monospaced)
    }
}

public enum PixelHaptics {
    @MainActor
    public static func tick() {
        let gen = UISelectionFeedbackGenerator()
        gen.selectionChanged()
    }

    @MainActor
    public static func shutterTap() {
        let gen = UIImpactFeedbackGenerator(style: .medium)
        gen.impactOccurred()
    }

    @MainActor
    public static func captureComplete() {
        let gen = UINotificationFeedbackGenerator()
        gen.notificationOccurred(.success)
    }

    @MainActor
    public static func softImpact() {
        let gen = UIImpactFeedbackGenerator(style: .light)
        gen.impactOccurred()
    }
}

/// Reusable Material You tonal pill background matching Pixel Camera 9.x
public struct PixelTonalPillModifier: ViewModifier {
    let isActive: Bool

    public func body(content: Content) -> some View {
        content
            .background(
                Capsule(style: .continuous)
                    .fill(isActive ? PixelTheme.accentContainer : PixelTheme.surfacePillGlass)
            )
            .overlay(
                Capsule(style: .continuous)
                    .stroke(isActive ? PixelTheme.accentPrimary.opacity(0.45) : PixelTheme.outlineSubtle, lineWidth: 1)
            )
    }
}

public extension View {
    func pixelTonalPill(isActive: Bool = false) -> some View {
        modifier(PixelTonalPillModifier(isActive: isActive))
    }
}
