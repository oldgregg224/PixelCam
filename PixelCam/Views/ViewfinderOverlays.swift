//
//  ViewfinderOverlays.swift
//  PixelCam
//
//  Pixel Camera viewfinder overlays:
//   - Composition grid (3x3, 4x4, Golden Ratio)
//   - Iconic Pixel dual-axis horizon leveler & flat-lay "+" crosshair
//   - Tap-to-focus circle reticle + AE/AF Lock pill
//   - Pixel Signature Brightness / Shadows / White Balance sliders
//   - Optional Pro Live RGB Histogram
//   - Status banners (Astrophotography, Night Sight, HDR+ Burst progress, Countdown)
//

import SwiftUI

// MARK: - Composition Grid Overlay

struct PixelGridOverlay: View {
    let gridType: GridTypeOption

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            Path { path in
                switch gridType {
                case .none:
                    break
                case .threeByThree:
                    for i in 1...2 {
                        let x = w * CGFloat(i) / 3.0
                        let y = h * CGFloat(i) / 3.0
                        path.move(to: CGPoint(x: x, y: 0))
                        path.addLine(to: CGPoint(x: x, y: h))
                        path.move(to: CGPoint(x: 0, y: y))
                        path.addLine(to: CGPoint(x: w, y: y))
                    }
                case .fourByFour:
                    for i in 1...3 {
                        let x = w * CGFloat(i) / 4.0
                        let y = h * CGFloat(i) / 4.0
                        path.move(to: CGPoint(x: x, y: 0))
                        path.addLine(to: CGPoint(x: x, y: h))
                        path.move(to: CGPoint(x: 0, y: y))
                        path.addLine(to: CGPoint(x: w, y: y))
                    }
                case .goldenRatio:
                    let phi1: CGFloat = 0.382
                    let phi2: CGFloat = 0.618
                    for r in [phi1, phi2] {
                        path.move(to: CGPoint(x: w * r, y: 0))
                        path.addLine(to: CGPoint(x: w * r, y: h))
                        path.move(to: CGPoint(x: 0, y: h * r))
                        path.addLine(to: CGPoint(x: w, y: h * r))
                    }
                }
            }
            .stroke(Color.white.opacity(0.28), lineWidth: 0.75)
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Pixel Dual-Axis Horizon & Flat-Lay Leveler

struct PixelLevelerOverlay: View {
    @ObservedObject var motion: MotionAndFramingManager

    var body: some View {
        ZStack {
            if motion.isTopDownMode {
                // Iconic Pixel Top-Down Dual Crosshair ("+" snaps gold when flat)
                ZStack {
                    CrosshairShape()
                        .stroke(Color.white.opacity(0.45), lineWidth: 1.5)
                        .frame(width: 28, height: 28)

                    CrosshairShape()
                        .stroke(
                            motion.isLevelAligned ? PixelTheme.pixelGold : Color.white,
                            lineWidth: motion.isLevelAligned ? 2.2 : 1.6
                        )
                        .frame(width: 28, height: 28)
                        .offset(
                            x: motion.flatLayOffset.x * 26,
                            y: motion.flatLayOffset.y * 26
                        )
                }
            } else if abs(motion.rollDegrees) < 28 {
                // Pixel Horizon Level Bar with live angle readout
                VStack(spacing: 4) {
                    ZStack {
                        // Reference center ticks
                        HStack(spacing: 56) {
                            Rectangle()
                                .fill(Color.white.opacity(0.45))
                                .frame(width: 14, height: 1.2)
                            Rectangle()
                                .fill(Color.white.opacity(0.45))
                                .frame(width: 14, height: 1.2)
                        }

                        // Rotating horizon line
                        Rectangle()
                            .fill(motion.isLevelAligned ? PixelTheme.pixelGold : Color.white.opacity(0.9))
                            .frame(width: 48, height: motion.isLevelAligned ? 2.2 : 1.5)
                            .rotationEffect(.degrees(-motion.rollDegrees))
                    }

                    Text("\(Int(round(abs(motion.rollDegrees))))°")
                        .font(PixelTheme.monoTelemetryFont(10))
                        .foregroundColor(motion.isLevelAligned ? PixelTheme.pixelGold : Color.white.opacity(0.8))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.black.opacity(0.45), in: Capsule())
                }
            }
        }
        .animation(.interactiveSpring(response: 0.14, dampingFraction: 0.85), value: motion.isLevelAligned)
        .allowsHitTesting(false)
    }
}

private struct CrosshairShape: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: rect.midX, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.midX, y: rect.maxY))
        p.move(to: CGPoint(x: rect.minX, y: rect.midY))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.midY))
        return p
    }
}

// MARK: - Pixel Tap-to-Focus Reticle

struct PixelFocusReticle: View {
    let point: CGPoint
    let isLocked: Bool

    @State private var scale: CGFloat = 1.35

    var body: some View {
        GeometryReader { geo in
            let pos = CGPoint(x: point.x * geo.size.width, y: point.y * geo.size.height)
            ZStack {
                Circle()
                    .stroke(isLocked ? PixelTheme.pixelGold : Color.white, lineWidth: 1.8)
                    .frame(width: 68, height: 68)
                Circle()
                    .fill((isLocked ? PixelTheme.pixelGold : Color.white).opacity(0.14))
                    .frame(width: 68, height: 68)
                if isLocked {
                    Image(systemName: "lock.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(PixelTheme.pixelGold)
                        .offset(y: -44)
                }
            }
            .scaleEffect(scale)
            .position(pos)
            .onAppear {
                withAnimation(.spring(response: 0.25, dampingFraction: 0.72)) {
                    scale = 1.0
                }
            }
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Pixel Signature Right-Side Sliders (Brightness, Shadows, White Balance)

struct PixelViewfinderSliders: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    var body: some View {
        VStack(spacing: 14) {
            // AE/AF Lock toggle button (exact Pixel Camera top pill above sliders)
            Button {
                viewModel.toggleAEAFLock()
            } label: {
                Image(systemName: viewModel.isAEAFLocked ? "lock.fill" : "lock.open")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(viewModel.isAEAFLocked ? .black : PixelTheme.onSurface)
                    .frame(width: 34, height: 34)
                    .background(
                        Circle().fill(viewModel.isAEAFLocked ? PixelTheme.pixelGold : PixelTheme.surfacePillGlass)
                    )
            }

            // Brightness (Exposure) vertical slider
            PixelVerticalSlider(
                value: Binding(
                    get: { viewModel.brightnessSliderEV },
                    set: { viewModel.updateBrightnessSlider($0) }
                ),
                range: -2.0...2.0,
                icon: "sun.max.fill",
                tint: PixelTheme.accentPrimary
            )

            // Shadows vertical slider (Pixel signature!)
            PixelVerticalSlider(
                value: Binding(
                    get: { viewModel.shadowsSlider },
                    set: { viewModel.updateShadowsSlider($0) }
                ),
                range: -1.0...1.0,
                icon: "circle.lefthalf.filled",
                tint: PixelTheme.accentPrimary
            )

            // White Balance vertical slider (Cool <-> Warm)
            PixelVerticalSlider(
                value: Binding(
                    get: { viewModel.whiteBalanceSlider },
                    set: { viewModel.updateWhiteBalanceSlider($0) }
                ),
                range: -1.0...1.0,
                icon: "thermometer.medium",
                tint: viewModel.whiteBalanceSlider >= 0 ? PixelTheme.pixelGold : PixelTheme.accentPrimary
            )

            if viewModel.hasModifiedControls {
                Button {
                    viewModel.resetManualControls()
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(PixelTheme.onAccentContainer)
                        .frame(width: 32, height: 32)
                        .background(Circle().fill(PixelTheme.accentContainer))
                }
                .transition(.scale.combined(with: .opacity))
            }
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 6)
        .background(
            Capsule(style: .continuous)
                .fill(Color.black.opacity(0.35))
        )
    }
}

private struct PixelVerticalSlider: View {
    @Binding var value: Float
    let range: ClosedRange<Float>
    let icon: String
    let tint: Color

    private let trackHeight: CGFloat = 96

    var body: some View {
        let norm = CGFloat((value - range.lowerBound) / max(range.upperBound - range.lowerBound, 0.001))
        let clamped = min(max(norm, 0), 1)
        let knobY = (1.0 - clamped) * trackHeight

        VStack(spacing: 6) {
            ZStack(alignment: .top) {
                Capsule()
                    .fill(Color.white.opacity(0.24))
                    .frame(width: 3, height: trackHeight)

                // Center detent tick
                Circle()
                    .fill(Color.white.opacity(0.65))
                    .frame(width: 5, height: 5)
                    .offset(y: trackHeight * 0.5 - 2.5)

                // Draggable thumb
                Circle()
                    .fill(abs(value) > 0.03 ? tint : Color.white)
                    .frame(width: 24, height: 24)
                    .overlay(
                        Image(systemName: icon)
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.black)
                    )
                    .shadow(color: .black.opacity(0.4), radius: 3)
                    .offset(y: knobY - 12)
            }
            .frame(width: 32, height: trackHeight)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { gesture in
                        let frac = 1.0 - Float(min(max(gesture.location.y / trackHeight, 0), 1))
                        let mapped = range.lowerBound + frac * (range.upperBound - range.lowerBound)
                        // Subtle magnetic snap at zero detent
                        value = abs(mapped) < 0.06 ? 0.0 : mapped
                    }
            )
        }
    }
}

// MARK: - Live Pro RGB Histogram View

struct LiveHistogramOverlayView: View {
    let histogram: LiveHistogramData

    var body: some View {
        Canvas { ctx, size in
            drawChannel(ctx: ctx, size: size, bins: histogram.redBins, color: Color.red.opacity(0.45))
            drawChannel(ctx: ctx, size: size, bins: histogram.greenBins, color: Color.green.opacity(0.45))
            drawChannel(ctx: ctx, size: size, bins: histogram.blueBins, color: Color.blue.opacity(0.45))
            drawChannel(ctx: ctx, size: size, bins: histogram.lumaBins, color: Color.white.opacity(0.55))
        }
        .frame(width: 118, height: 42)
        .padding(6)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color.black.opacity(0.58))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.white.opacity(0.14), lineWidth: 0.75)
        )
        .allowsHitTesting(false)
    }

    private func drawChannel(ctx: GraphicsContext, size: CGSize, bins: [Float], color: Color) {
        guard !bins.isEmpty else { return }
        var path = Path()
        path.move(to: CGPoint(x: 0, y: size.height))
        let dx = size.width / CGFloat(max(bins.count - 1, 1))
        for (i, val) in bins.enumerated() {
            let x = CGFloat(i) * dx
            let y = size.height * (1.0 - CGFloat(min(max(val, 0), 1)))
            path.addLine(to: CGPoint(x: x, y: y))
        }
        path.addLine(to: CGPoint(x: size.width, y: size.height))
        path.closeSubpath()
        ctx.fill(path, with: .color(color))
    }
}
