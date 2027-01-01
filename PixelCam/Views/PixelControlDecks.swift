//
//  PixelControlDecks.swift
//  PixelCam
//
//  Exact Google Pixel Camera 9.x lower control architecture:
//   - Floating Lens & Zoom Pill (.5 | 1x | 2x | 5x) + Super Res Zoom ruler dial
//   - Shutter Row: Switch Camera | Morphing Pixel Shutter + HDR+ progress arc | Gallery Thumbnail
//   - Mode Carousel: Action Pan | Long Exposure | Portrait | Photo | Night Sight | Panorama
//   - Bottom Deck: Quick Settings Gear | Photo / Video segmented pill | Pro Controls Sliders
//

import SwiftUI

// MARK: - Pixel Floating Lens & Super Res Zoom Pill Bar

struct PixelZoomControlBar: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    var body: some View {
        VStack(spacing: 8) {
            if viewModel.showZoomRuler && !viewModel.isFrontCamera {
                // Tactile Pixel Super Res Zoom ruler slider
                VStack(spacing: 4) {
                    HStack(spacing: 6) {
                        Text(String(format: "%.1fx", viewModel.displayZoomFactor))
                            .font(PixelTheme.labelFont(13, weight: .bold))
                            .foregroundColor(PixelTheme.onAccentContainer)
                        if viewModel.isSuperResZoomActive {
                            Text("SUPER RES")
                                .font(.system(size: 9, weight: .heavy, design: .rounded))
                                .foregroundColor(.black)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(PixelTheme.accentPrimary, in: Capsule())
                        }
                    }

                    Slider(
                        value: Binding(
                            get: { Double(viewModel.displayZoomFactor) },
                            set: { viewModel.setZoom(CGFloat($0)) }
                        ),
                        in: Double(viewModel.capabilities.availableBackLenses.first?.zoomFactor ?? 1.0)...Double(viewModel.capabilities.maxSuperResZoom)
                    )
                    .tint(PixelTheme.accentPrimary)
                    .frame(width: 240)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .background(PixelTheme.surfacePillGlass, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            if !viewModel.isFrontCamera {
                HStack(spacing: 4) {
                    ForEach(viewModel.capabilities.availableBackLenses) { lens in
                        let isSelected = abs(viewModel.displayZoomFactor - lens.zoomFactor) < 0.24
                        Button {
                            withAnimation(.spring(response: 0.25, dampingFraction: 0.8)) {
                                viewModel.selectLens(lens)
                            }
                        } label: {
                            Text(isSelected ? formattedZoom(viewModel.displayZoomFactor, fallback: lens.displayLabel) : lens.displayLabel)
                                .font(.system(size: 12, weight: isSelected ? .bold : .semibold, design: .rounded))
                                .foregroundColor(isSelected ? .black : PixelTheme.onSurface)
                                .frame(minWidth: 36, minHeight: 32)
                                .padding(.horizontal, isSelected ? 6 : 2)
                                .background(
                                    Capsule(style: .continuous)
                                        .fill(isSelected ? PixelTheme.accentPrimary : Color.clear)
                                )
                        }
                    }
                }
                .padding(4)
                .background(PixelTheme.surfacePillGlass, in: Capsule(style: .continuous))
                .overlay(Capsule().stroke(PixelTheme.outlineSubtle, lineWidth: 1))
                .onLongPressGesture(minimumDuration: 0.25) {
                    PixelHaptics.tick()
                    withAnimation(.spring(response: 0.3, dampingFraction: 0.82)) {
                        viewModel.showZoomRuler.toggle()
                    }
                }
            }
        }
    }

    private func formattedZoom(_ value: CGFloat, fallback: String) -> String {
        if abs(value - 0.5) < 0.08 { return ".5x" }
        if abs(value - round(value)) < 0.08 {
            return "\(Int(round(value)))x"
        }
        return String(format: "%.1fx", value)
    }
}

// MARK: - Pixel Shutter Row

struct PixelShutterDeck: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    var body: some View {
        HStack(alignment: .center) {
            // Left: Switch Front/Back Camera button (Material You circular tonal surface)
            Button {
                viewModel.toggleFrontBackCamera()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.system(size: 20, weight: .medium))
                    .foregroundColor(PixelTheme.onSurface)
                    .frame(width: 52, height: 52)
                    .background(Circle().fill(PixelTheme.surfaceContainer))
            }

            Spacer()

            // Center: Iconic Morphing Pixel Shutter Button
            PixelShutterButton(viewModel: viewModel)

            Spacer()

            // Right: Circular Gallery Thumbnail with subtle capture ring
            Button {
                if viewModel.capturedGallery.first != nil {
                    PixelHaptics.tick()
                    viewModel.selectedReviewItem = viewModel.capturedGallery.first
                    viewModel.showPhotoReviewer = true
                }
            } label: {
                ZStack {
                    Circle()
                        .fill(PixelTheme.surfaceContainer)
                        .frame(width: 52, height: 52)

                    if let latest = viewModel.capturedGallery.first {
                        Image(uiImage: latest.previewImage)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 50, height: 50)
                            .clipShape(Circle())
                            .overlay(
                                Circle()
                                    .stroke(Color.white.opacity(0.25), lineWidth: 1.5)
                            )
                    } else {
                        Image(systemName: "photo.on.rectangle")
                            .font(.system(size: 18, weight: .medium))
                            .foregroundColor(PixelTheme.onSurfaceVariant)
                    }
                }
            }
        }
        .padding(.horizontal, 32)
    }
}

private struct PixelShutterButton: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    @State private var isPressed = false

    var body: some View {
        Button {
            viewModel.triggerShutter()
        } label: {
            ZStack {
                // Outer translucent Pixel ring
                Circle()
                    .stroke(Color.white.opacity(0.32), lineWidth: 4.5)
                    .frame(width: 80, height: 80)

                // Active capture progress ring (HDR+ Enhanced / Night Sight / Astrophotography)
                if viewModel.isCapturing {
                    Circle()
                        .trim(from: 0, to: max(CGFloat(viewModel.captureProgress), 0.08))
                        .stroke(
                            viewModel.isAstrophotographyReady || viewModel.activeMode == .nightSight
                                ? PixelTheme.pixelGold
                                : PixelTheme.accentPrimary,
                            style: StrokeStyle(lineWidth: 4.5, lineCap: .round)
                        )
                        .frame(width: 80, height: 80)
                        .rotationEffect(.degrees(-90))
                        .animation(.linear(duration: 0.15), value: viewModel.captureProgress)
                }

                // Inner morphing button body
                if viewModel.captureCategory == .video {
                    RoundedRectangle(
                        cornerRadius: viewModel.isRecordingVideo ? 10 : 32,
                        style: .continuous
                    )
                    .fill(PixelTheme.pixelRecordRed)
                    .frame(
                        width: viewModel.isRecordingVideo ? 30 : 62,
                        height: viewModel.isRecordingVideo ? 30 : 62
                    )
                    .animation(.spring(response: 0.25, dampingFraction: 0.75), value: viewModel.isRecordingVideo)
                } else {
                    Circle()
                        .fill(innerFillColor)
                        .frame(width: 64, height: 64)
                        .overlay(centerGlyph)
                }
            }
            .scaleEffect(isPressed ? 0.92 : 1.0)
        }
        .buttonStyle(.plain)
        .simultaneousGesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    withAnimation(.easeOut(duration: 0.08)) { isPressed = true }
                }
                .onEnded { _ in
                    withAnimation(.spring(response: 0.25, dampingFraction: 0.65)) { isPressed = false }
                }
        )
    }

    private var innerFillColor: Color {
        if viewModel.activeMode == .nightSight || viewModel.isLowLightAutoNightSightActive {
            return PixelTheme.surfaceHigh
        }
        return Color.white
    }

    @ViewBuilder
    private var centerGlyph: some View {
        if viewModel.isAstrophotographyReady {
            Image(systemName: "sparkles")
                .font(.system(size: 26, weight: .semibold))
                .foregroundColor(PixelTheme.pixelGold)
        } else if viewModel.activeMode == .nightSight || viewModel.isLowLightAutoNightSightActive {
            Image(systemName: "moon.fill")
                .font(.system(size: 24, weight: .semibold))
                .foregroundColor(PixelTheme.pixelGold)
        } else if viewModel.activeMode == .actionPan {
            Image(systemName: "figure.run")
                .font(.system(size: 22, weight: .bold))
                .foregroundColor(.black.opacity(0.85))
        } else if viewModel.activeMode == .longExposure {
            Image(systemName: "wand.and.stars")
                .font(.system(size: 22, weight: .bold))
                .foregroundColor(.black.opacity(0.85))
        } else {
            EmptyView()
        }
    }
}

// MARK: - Pixel 9.x Mode Carousel

struct PixelModeCarousel: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    private var modes: [CameraMode] {
        viewModel.captureCategory == .photo ? CameraMode.photoModes : CameraMode.videoModes
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(modes) { mode in
                        let selected = viewModel.activeMode == mode
                        Button {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                                viewModel.selectMode(mode)
                                proxy.scrollTo(mode.id, anchor: .center)
                            }
                        } label: {
                            Text(mode.rawValue)
                                .font(PixelTheme.labelFont(13.5, weight: selected ? .semibold : .medium))
                                .foregroundColor(selected ? PixelTheme.onAccentContainer : PixelTheme.onSurfaceVariant)
                                .padding(.horizontal, 14)
                                .padding(.vertical, 8)
                                .background(
                                    Capsule(style: .continuous)
                                        .fill(selected ? PixelTheme.surfaceContainer : Color.clear)
                                )
                        }
                        .id(mode.id)
                    }
                }
                .padding(.horizontal, 28)
            }
            .onAppear {
                proxy.scrollTo(viewModel.activeMode.id, anchor: .center)
            }
            .onChange(of: viewModel.activeMode) { _, newMode in
                withAnimation(.easeInOut(duration: 0.2)) {
                    proxy.scrollTo(newMode.id, anchor: .center)
                }
            }
        }
    }
}

// MARK: - Pixel 9.x Bottom Navigation Bar (Quick Settings | Photo/Video Switch | Pro Controls)

struct PixelBottomUtilityBar: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    var body: some View {
        HStack {
            // Left: Quick Settings Drawer trigger (exact Pixel 9 bottom-left gear/sliders button)
            Button {
                PixelHaptics.tick()
                viewModel.showQuickSettings = true
            } label: {
                Image(systemName: "gearshape.fill")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundColor(PixelTheme.onSurface)
                    .frame(width: 44, height: 44)
                    .background(Circle().fill(PixelTheme.surfaceLow))
            }

            Spacer()

            // Center: Authentic Pixel 9.x Photo / Video Material You segmented pill
            HStack(spacing: 4) {
                categoryButton(.photo, icon: "camera.fill")
                categoryButton(.video, icon: "video.fill")
            }
            .padding(4)
            .background(Capsule().fill(PixelTheme.surfaceLow))
            .overlay(Capsule().stroke(PixelTheme.outlineSubtle, lineWidth: 1))

            Spacer()

            // Right: Pixel 8/9/10 Pro Controls Toggle button
            Button {
                PixelHaptics.tick()
                withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                    viewModel.showProControlsBar.toggle()
                }
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundColor(viewModel.showProControlsBar ? PixelTheme.onAccentContainer : PixelTheme.onSurface)
                    .frame(width: 44, height: 44)
                    .background(
                        Circle().fill(viewModel.showProControlsBar ? PixelTheme.accentContainer : PixelTheme.surfaceLow)
                    )
            }
        }
        .padding(.horizontal, 24)
    }

    private func categoryButton(_ cat: CaptureCategory, icon: String) -> some View {
        let isActive = viewModel.captureCategory == cat
        return Button {
            withAnimation(.spring(response: 0.26, dampingFraction: 0.8)) {
                viewModel.selectCategory(cat)
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.system(size: 13, weight: .semibold))
                Text(cat.rawValue)
                    .font(PixelTheme.labelFont(13, weight: .semibold))
            }
            .foregroundColor(isActive ? PixelTheme.onAccentContainer : PixelTheme.onSurfaceVariant)
            .padding(.horizontal, 16)
            .padding(.vertical, 9)
            .background(
                Capsule(style: .continuous)
                    .fill(isActive ? PixelTheme.surfaceHigh : Color.clear)
            )
        }
    }
}
