//
//  PixelCameraView.swift
//  PixelCam
//
//  Main Google Pixel Camera 9.x interface uniting the live Metal viewfinder,
//  framing hints, on-viewfinder Brightness/Shadows/WB sliders, Zoom pill,
//  Pro Controls deck, morphing Pixel shutter, Mode carousel, and Quick Settings.
//

import SwiftUI

public struct PixelCameraView: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    @ObservedObject var settings: PixelSettingsStore
    @Environment(\.scenePhase) private var scenePhase
    @State private var pinchStartZoom: CGFloat = 1.0

    public init(viewModel: PixelCameraViewModel) {
        self.viewModel = viewModel
        self.settings = viewModel.settings
    }

    public var body: some View {
        ZStack {
            PixelTheme.canvasBlack.ignoresSafeArea()

            VStack(spacing: 0) {
                // Top Pixel Status Pill Strip & Pull-Down Quick Settings Handle
                topStatusBar
                    .padding(.top, 6)
                    .padding(.bottom, 8)

                // Live Metal Viewfinder Container (4:3 or 16:9)
                viewfinderContainer
                    .layoutPriority(1)

                // Bottom Pixel Control Architecture
                VStack(spacing: 12) {
                    if viewModel.showProControlsBar && settings.enableProControls {
                        PixelProControlsBar(viewModel: viewModel)
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    } else if viewModel.activeMode == .portrait {
                        portraitAperturePill
                    }

                    PixelShutterDeck(viewModel: viewModel)
                        .padding(.top, 4)

                    PixelModeCarousel(viewModel: viewModel)

                    PixelBottomUtilityBar(viewModel: viewModel)
                        .padding(.bottom, 8)
                }
                .padding(.top, 10)
                .background(PixelTheme.canvasBlack)
            }

            // Permission Denied Overlay (if user denied camera access)
            if let message = viewModel.permissionDeniedMessage {
                permissionErrorOverlay(message: message)
            }
        }
        .onAppear { viewModel.onAppear() }
        .onDisappear { viewModel.onDisappear() }
        .onChange(of: scenePhase) { _, newPhase in
            viewModel.handleScenePhaseChange(newPhase)
        }
        .sheet(isPresented: $viewModel.showQuickSettings) {
            PixelQuickSettingsSheet(viewModel: viewModel, settings: settings)
                .presentationDetents([.height(430), .medium])
                .presentationDragIndicator(.hidden)
                .presentationBackground(.clear)
        }
        .sheet(isPresented: $viewModel.showFullSettings) {
            PixelSettingsView(viewModel: viewModel, settings: settings)
        }
        .fullScreenCover(isPresented: $viewModel.showPhotoReviewer) {
            if let item = viewModel.selectedReviewItem {
                PixelPhotoReviewView(viewModel: viewModel, item: item)
            }
        }
    }

    // MARK: - Top Status Bar (Pixel Camera 9.x active indicator pills + swipe-down settings)

    private var topStatusBar: some View {
        HStack(spacing: 8) {
            // Left: Active Pixel Engine / Profile pill (tap to open Pro Quick Settings)
            Button {
                PixelHaptics.tick()
                viewModel.quickSettingsTab = 1
                viewModel.showQuickSettings = true
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(PixelTheme.accentPrimary)
                        .frame(width: 6, height: 6)
                    Text(settings.hdrPlusMode == .hdrPlusEnhanced ? "HDR+ E" : "HDR+")
                        .font(PixelTheme.monoTelemetryFont(11))
                    if settings.ultraHDREnabled {
                        Text("UHDR")
                            .font(.system(size: 9, weight: .heavy, design: .rounded))
                            .foregroundColor(.black)
                            .padding(.horizontal, 4)
                            .padding(.vertical, 1)
                            .background(PixelTheme.accentPrimary, in: Capsule())
                    }
                    if settings.neuralAI.enabled {
                        Text("AI")
                            .font(.system(size: 9, weight: .heavy, design: .rounded))
                            .foregroundColor(.black)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(PixelTheme.pixelGold, in: Capsule())
                    }
                }
                .foregroundColor(PixelTheme.onSurface)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .pixelTonalPill()
            }

            Spacer()

            // Center: Recording Timer or Quick-Settings Pull Pill
            if viewModel.isRecordingVideo {
                HStack(spacing: 6) {
                    Circle()
                        .fill(PixelTheme.pixelRecordRed)
                        .frame(width: 8, height: 8)
                    Text(formatDuration(viewModel.videoElapsedSeconds))
                        .font(PixelTheme.monoTelemetryFont(13))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(PixelTheme.pixelRecordRed.opacity(0.28), in: Capsule())
            } else {
                Button {
                    PixelHaptics.tick()
                    viewModel.quickSettingsTab = 0
                    viewModel.showQuickSettings = true
                } label: {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(PixelTheme.onSurfaceVariant)
                        .frame(width: 40, height: 24)
                        .background(Capsule().fill(PixelTheme.surfaceLow))
                }
            }

            Spacer()

            // Right: Active status badges (RAW, 48MP, Flash, Timer)
            HStack(spacing: 6) {
                if settings.rawOutput == .rawPlusJpeg {
                    statusChip("RAW", color: PixelTheme.accentPrimary)
                }
                if settings.resolution == .mp48 && viewModel.capabilities.supports48MP {
                    statusChip("48MP", color: PixelTheme.pixelGold)
                }
                if settings.flash != .off {
                    Image(systemName: settings.flash.iconName)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(PixelTheme.pixelGold)
                        .padding(6)
                        .background(Circle().fill(PixelTheme.surfaceLow))
                }
                if settings.timer != .off {
                    statusChip(settings.timer.label, color: PixelTheme.pixelGold)
                }
                // Live ISO/Shutter telemetry readout
                Text("ISO \(Int(viewModel.currentISO))")
                    .font(PixelTheme.monoTelemetryFont(10))
                    .foregroundColor(PixelTheme.onSurfaceVariant)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(PixelTheme.surfaceLow))
            }
        }
        .padding(.horizontal, 16)
    }

    private func statusChip(_ text: String, color: Color) -> some View {
        Text(text)
            .font(PixelTheme.monoTelemetryFont(10))
            .foregroundColor(color)
            .padding(.horizontal, 7)
            .padding(.vertical, 4)
            .background(Capsule().fill(PixelTheme.surfaceLow))
    }

    // MARK: - Live Metal Viewfinder + Overlays

    private var viewfinderContainer: some View {
        GeometryReader { geo in
            let ratio = settings.aspectRatio.portraitAspectRatio
            let fittedHeight = min(geo.size.height, geo.size.width / ratio)
            let fittedWidth = min(geo.size.width, fittedHeight * ratio)

            ZStack {
                // Live 60fps Metal Viewfinder
                MetalViewfinderView(viewModel: viewModel)
                    .frame(width: fittedWidth, height: fittedHeight)
                    .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
                    .contentShape(Rectangle())
                    .onTapGesture(count: 2) {
                        handleDoubleTap()
                    }
                    .onTapGesture { location in
                        let normX = min(max(location.x / max(fittedWidth, 1), 0), 1)
                        let normY = min(max(location.y / max(fittedHeight, 1), 0), 1)
                        viewModel.handleTapToFocus(normalizedPoint: CGPoint(x: normX, y: normY))
                    }
                    .gesture(
                        MagnificationGesture()
                            .onChanged { scale in
                                viewModel.setZoom(pinchStartZoom * scale)
                            }
                            .onEnded { _ in
                                pinchStartZoom = viewModel.displayZoomFactor
                            }
                    )
                    .onChange(of: viewModel.displayZoomFactor) { _, newZoom in
                        pinchStartZoom = newZoom
                    }

                // Composition Grid Overlay
                PixelGridOverlay(gridType: settings.gridType)
                    .frame(width: fittedWidth, height: fittedHeight)
                    .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))

                // Iconic Pixel Dual-Axis Leveler / Flat-Lay Crosshair
                if settings.showFramingHints {
                    PixelLevelerOverlay(motion: viewModel.motionManager)
                }

                // Tap-to-Focus Reticle
                if let pt = viewModel.focusReticlePoint {
                    PixelFocusReticle(point: pt, isLocked: viewModel.isAEAFLocked)
                        .frame(width: fittedWidth, height: fittedHeight)
                }

                // Top-Left Live RGB Histogram (Pro toggle)
                if settings.showLiveHistogram {
                    VStack {
                        HStack {
                            LiveHistogramOverlayView(histogram: viewModel.liveHistogram)
                                .padding(12)
                            Spacer()
                        }
                        Spacer()
                    }
                    .frame(width: fittedWidth, height: fittedHeight)
                }

                // Top-Center Contextual Pixel Banner (Astrophotography / Night Sight / Capture status)
                VStack {
                    if let banner = activeContextBanner {
                        HStack(spacing: 6) {
                            Image(systemName: banner.icon)
                                .font(.system(size: 12, weight: .bold))
                            Text(banner.text)
                                .font(PixelTheme.labelFont(12, weight: .semibold))
                        }
                        .foregroundColor(banner.tint)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(PixelTheme.surfacePillGlass, in: Capsule())
                        .padding(.top, 12)
                        .transition(.move(edge: .top).combined(with: .opacity))
                    }
                    Spacer()
                }
                .frame(width: fittedWidth, height: fittedHeight)

                // Right-Side Pixel Signature Brightness / Shadows / WB Sliders
                if viewModel.showViewfinderSliders && !viewModel.showProControlsBar {
                    HStack {
                        Spacer()
                        PixelViewfinderSliders(viewModel: viewModel)
                            .padding(.trailing, 10)
                    }
                    .frame(width: fittedWidth, height: fittedHeight)
                    .transition(.move(edge: .trailing).combined(with: .opacity))
                }

                // Bottom-Center Floating Pixel Lens & Super Res Zoom Pill
                VStack {
                    Spacer()
                    PixelZoomControlBar(viewModel: viewModel)
                        .padding(.bottom, 12)
                }
                .frame(width: fittedWidth, height: fittedHeight)

                // Timer Countdown Giant Overlay
                if viewModel.countdownRemaining > 0 {
                    Text("\(viewModel.countdownRemaining)")
                        .font(.system(size: 96, weight: .bold, design: .rounded))
                        .foregroundColor(.white)
                        .shadow(color: .black.opacity(0.6), radius: 12)
                        .transition(.scale.combined(with: .opacity))
                }

                // Subtle Shutter Flash Feedback
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .fill(Color.black.opacity(viewModel.shutterFlashOpacity))
                    .frame(width: fittedWidth, height: fittedHeight)
                    .allowsHitTesting(false)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var activeContextBanner: (icon: String, text: String, tint: Color)? {
        if let status = viewModel.captureStatusBanner {
            return ("cpu", status, PixelTheme.accentPrimary)
        }
        if viewModel.isAstrophotographyReady {
            return ("sparkles", "Astrophotography on • Tripod detected", PixelTheme.pixelGold)
        }
        if viewModel.isLowLightAutoNightSightActive {
            return ("moon.fill", "Night Sight ready • Hold still", PixelTheme.pixelGold)
        }
        if viewModel.activeMode == .nightSight {
            return ("moon.stars.fill", "Night Sight • Steady for Astro", PixelTheme.pixelGold)
        }
        if viewModel.activeMode == .actionPan || viewModel.activeMode == .longExposure {
            return (viewModel.activeMode.iconName, viewModel.activeMode.subtitleHint, PixelTheme.onSurface)
        }
        return nil
    }

    private var portraitAperturePill: some View {
        HStack(spacing: 12) {
            Image(systemName: "camera.aperture")
                .foregroundColor(PixelTheme.accentPrimary)
            Text(String(format: "f/%.1f", viewModel.portraitFStop))
                .font(PixelTheme.monoTelemetryFont(12.5))
                .foregroundColor(PixelTheme.onSurface)
                .frame(width: 44, alignment: .leading)
            Slider(
                value: Binding(
                    get: { Double(viewModel.portraitFStop) },
                    set: { viewModel.portraitFStop = Float($0) }
                ),
                in: 1.4...8.0,
                step: 0.2
            )
            .tint(PixelTheme.accentPrimary)
            .frame(width: 165)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .pixelTonalPill()
    }

    private func handleDoubleTap() {
        switch settings.doubleTapAction {
        case .zoom:
            let nextZoom: CGFloat = viewModel.displayZoomFactor < 1.8 ? 2.0 : 1.0
            withAnimation(.spring(response: 0.28, dampingFraction: 0.8)) {
                viewModel.setZoom(nextZoom)
            }
        case .switchCamera:
            viewModel.toggleFrontBackCamera()
        case .off:
            break
        }
    }

    private func formatDuration(_ totalSeconds: Int) -> String {
        let m = totalSeconds / 60
        let s = totalSeconds % 60
        return String(format: "%02d:%02d", m, s)
    }

    private func permissionErrorOverlay(message: String) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "camera.badge.ellipsis")
                .font(.system(size: 44))
                .foregroundColor(PixelTheme.accentPrimary)
            Text("Camera Access Required")
                .font(PixelTheme.titleFont(20))
                .foregroundColor(PixelTheme.onSurface)
            Text(message)
                .font(PixelTheme.labelFont(14, weight: .regular))
                .foregroundColor(PixelTheme.onSurfaceVariant)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 32)
            Button("Open iOS Settings") {
                if let url = URL(string: UIApplication.openSettingsURLString) {
                    UIApplication.shared.open(url)
                }
            }
            .font(PixelTheme.labelFont(14, weight: .semibold))
            .foregroundColor(PixelTheme.onAccentContainer)
            .padding(.horizontal, 22)
            .padding(.vertical, 12)
            .background(Capsule().fill(PixelTheme.accentContainer))
        }
        .padding(28)
        .background(RoundedRectangle(cornerRadius: 28, style: .continuous).fill(PixelTheme.surfaceLow))
        .padding(24)
    }
}
