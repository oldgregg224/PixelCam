//
//  PixelPhotoReviewView.swift
//  PixelCam
//
//  Built-in Pixel Photo Reviewer & Non-Destructive AI Look Studio:
//   - Full-screen pinch-to-zoom preview
//   - Instant Before / After AI comparison (toggle button OR press-and-hold on image)
//   - Live AI Strength slider (0% - 100%) re-running ANE Semantic + PixelDetailNet
//   - Computational HDR+ & ANE AI telemetry card
//   - Instant GPU re-render across iconic Pixel Look profiles from cached linear RAW
//

import SwiftUI

struct PixelPhotoReviewView: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    let item: CapturedPhotoItem
    @Environment(\.dismiss) private var dismiss

    @State private var afterImage: UIImage
    @State private var beforeImage: UIImage?
    @State private var activeProfile: PixelLookProfile
    @State private var aiStrength: Float
    @State private var showBeforeToggle = false
    @State private var isHoldingBefore = false
    @State private var showTelemetry = true
    @State private var zoomScale: CGFloat = 1.0

    init(viewModel: PixelCameraViewModel, item: CapturedPhotoItem) {
        self.viewModel = viewModel
        self.item = item
        self._afterImage = State(initialValue: item.previewImage)
        self._beforeImage = State(initialValue: item.beforeAIImage)
        self._activeProfile = State(initialValue: item.metadata.profileUsed)
        self._aiStrength = State(initialValue: item.metadata.neuralReport.wasApplied
            ? item.metadata.neuralReport.strengthApplied
            : viewModel.settings.neuralAI.strength)
    }

    private var showingBefore: Bool {
        (showBeforeToggle || isHoldingBefore) && beforeImage != nil
    }

    private var activeDisplayImage: UIImage {
        if showingBefore, let before = beforeImage {
            return before
        }
        return afterImage
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Full-screen zoomable photo + Hold-to-Compare Before AI
            Image(uiImage: activeDisplayImage)
                .resizable()
                .scaledToFit()
                .scaleEffect(zoomScale)
                .gesture(
                    MagnificationGesture()
                        .onChanged { val in zoomScale = min(max(val, 1.0), 5.0) }
                        .onEnded { _ in
                            if zoomScale < 1.1 {
                                withAnimation(.spring()) { zoomScale = 1.0 }
                            }
                        }
                )
                .onTapGesture(count: 2) {
                    withAnimation(.spring()) {
                        zoomScale = zoomScale > 1.2 ? 1.0 : 2.5
                    }
                }
                .onLongPressGesture(minimumDuration: 0.15, maximumDistance: 40, pressing: { pressing in
                    if beforeImage != nil {
                        isHoldingBefore = pressing
                    }
                }, perform: {})

            // Floating Before / After indicator pill while comparing
            if showingBefore {
                VStack {
                    Text("BEFORE AI (HDR+ RAW)")
                        .font(PixelTheme.monoTelemetryFont(11))
                        .foregroundColor(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.black.opacity(0.75), in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.25), lineWidth: 1))
                        .padding(.top, 64)
                    Spacer()
                }
                .allowsHitTesting(false)
            }

            VStack {
                // Top Bar
                HStack {
                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 16, weight: .bold))
                            .foregroundColor(.white)
                            .frame(width: 40, height: 40)
                            .background(Circle().fill(PixelTheme.surfacePillGlass))
                    }

                    Spacer()

                    HStack(spacing: 6) {
                        if item.metadata.neuralReport.wasApplied {
                            badge("AI • \(item.metadata.neuralReport.badgeSummary)", color: PixelTheme.pixelGold)
                        }
                        if item.metadata.ultraHDRActive {
                            badge("Ultra HDR", color: PixelTheme.accentPrimary)
                        }
                        if item.metadata.superResActive {
                            badge("Super Res", color: PixelTheme.pixelGreen)
                        }
                    }

                    Spacer()

                    Button {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            showTelemetry.toggle()
                        }
                    } label: {
                        Image(systemName: "info.circle")
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundColor(showTelemetry ? PixelTheme.accentPrimary : .white)
                            .frame(width: 40, height: 40)
                            .background(Circle().fill(PixelTheme.surfacePillGlass))
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 10)

                Spacer()

                // Bottom Computational Telemetry + AI Before/After & Live Profile Re-Render Studio
                VStack(spacing: 10) {
                    if showTelemetry {
                        telemetryCard
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    }

                    // Pixel AI Before/After Toggle & Live Strength Studio
                    VStack(spacing: 10) {
                        HStack(spacing: 10) {
                            // Before / After Toggle Button
                            if beforeImage != nil {
                                Button {
                                    PixelHaptics.tick()
                                    showBeforeToggle.toggle()
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: showBeforeToggle ? "eye.slash" : "sparkles")
                                            .font(.system(size: 11, weight: .bold))
                                        Text(showBeforeToggle ? "Before AI" : "AI Enhanced")
                                            .font(PixelTheme.labelFont(12, weight: .bold))
                                    }
                                    .foregroundColor(showBeforeToggle ? PixelTheme.onSurface : .black)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .background(
                                        Capsule().fill(showBeforeToggle ? PixelTheme.surfaceHigh : PixelTheme.pixelGold)
                                    )
                                }
                            }

                            HStack(spacing: 6) {
                                Text("AI")
                                    .font(PixelTheme.monoTelemetryFont(11))
                                    .foregroundColor(PixelTheme.pixelGold)
                                Slider(
                                    value: Binding(
                                        get: { Double(aiStrength) },
                                        set: { aiStrength = Float($0) }
                                    ),
                                    in: 0.0...1.0,
                                    onEditingChanged: { editing in
                                        if !editing {
                                            applyRerender(profile: activeProfile, strength: aiStrength)
                                        }
                                    }
                                )
                                .tint(PixelTheme.pixelGold)
                                Text("\(Int(round(aiStrength * 100)))%")
                                    .font(PixelTheme.monoTelemetryFont(11))
                                    .foregroundColor(PixelTheme.onSurfaceVariant)
                                    .frame(width: 34, alignment: .trailing)
                            }
                        }
                        .padding(.horizontal, 16)

                        // Instant Non-Destructive Pixel Look Profile Strip
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(PixelLookProfile.allCases.filter { $0 != .custom }) { profile in
                                    let selected = activeProfile == profile
                                    Button {
                                        PixelHaptics.tick()
                                        activeProfile = profile
                                        applyRerender(profile: profile, strength: aiStrength)
                                    } label: {
                                        Text(profile.rawValue)
                                            .font(PixelTheme.labelFont(12.5, weight: .semibold))
                                            .foregroundColor(selected ? PixelTheme.onAccentContainer : PixelTheme.onSurface)
                                            .padding(.horizontal, 14)
                                            .padding(.vertical, 8)
                                            .background(
                                                Capsule().fill(selected ? PixelTheme.accentContainer : PixelTheme.surfaceContainer)
                                            )
                                    }
                                }
                            }
                            .padding(.horizontal, 16)
                        }
                    }
                    .padding(.vertical, 12)
                    .background(PixelTheme.surfaceLow.opacity(0.94), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
                    .padding(.horizontal, 12)
                }
                .padding(.bottom, 16)
            }
        }
    }

    private func applyRerender(profile: PixelLookProfile, strength: Float) {
        showBeforeToggle = false
        if let result = viewModel.rerenderPhoto(
            item,
            withProfile: profile,
            aiEnabled: strength > 0.01,
            aiStrength: strength
        ) {
            afterImage = result.after
            beforeImage = result.before
        }
    }

    private var telemetryCard: some View {
        let m = item.metadata
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("\(m.mode.rawValue) • \(m.hdrPlusMode.rawValue)")
                    .font(PixelTheme.labelFont(13.5, weight: .bold))
                    .foregroundColor(PixelTheme.onSurface)
                Spacer()
                if m.neuralReport.wasApplied {
                    Text("AI \(m.neuralReport.inferenceTimeMs)ms • Total \(m.processingTimeMs)ms")
                        .font(PixelTheme.monoTelemetryFont(10.5))
                        .foregroundColor(PixelTheme.pixelGold)
                } else {
                    Text("\(m.processingTimeMs) ms")
                        .font(PixelTheme.monoTelemetryFont(11))
                        .foregroundColor(PixelTheme.accentPrimary)
                }
            }

            HStack(spacing: 12) {
                statPill(label: "FRAMES", value: "\(m.mergedFrameCount) RAW")
                statPill(label: "SNR GAIN", value: String(format: "+%.1f dB", m.estimatedSNRBoostDB))
                statPill(label: "EXPOSURE", value: "\(m.shutterDisplay) • ISO \(Int(m.iso))")
                statPill(label: "OPTICS", value: "\(m.focalLengthEquivalentMM)mm f/\(String(format: "%.1f", m.apertureFNumber))")
            }
        }
        .padding(14)
        .background(PixelTheme.surfacePillGlass, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .stroke(PixelTheme.outlineSubtle, lineWidth: 1)
        )
        .padding(.horizontal, 12)
    }

    private func statPill(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 9, weight: .bold, design: .rounded))
                .foregroundColor(PixelTheme.onSurfaceVariant)
            Text(value)
                .font(PixelTheme.monoTelemetryFont(10.5))
                .foregroundColor(PixelTheme.onSurface)
        }
    }

    private func badge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .heavy, design: .rounded))
            .foregroundColor(.black)
            .lineLimit(1)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(color, in: Capsule())
    }
}
