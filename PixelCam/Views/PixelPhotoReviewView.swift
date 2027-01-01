//
//  PixelPhotoReviewView.swift
//  PixelCam
//
//  Built-in Pixel Photo Reviewer & Non-Destructive Look Studio:
//   - Full-screen pinch-to-zoom preview
//   - Computational HDR+ telemetry card (merged frames, SNR boost, EXIF, Ultra HDR)
//   - Instant GPU re-render with any iconic Pixel Look profile directly from the merged linear RAW!
//

import SwiftUI

struct PixelPhotoReviewView: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    let item: CapturedPhotoItem
    @Environment(\.dismiss) private var dismiss

    @State private var displayedImage: UIImage
    @State private var activeProfile: PixelLookProfile
    @State private var showTelemetry = true
    @State private var zoomScale: CGFloat = 1.0

    init(viewModel: PixelCameraViewModel, item: CapturedPhotoItem) {
        self.viewModel = viewModel
        self.item = item
        self._displayedImage = State(initialValue: item.previewImage)
        self._activeProfile = State(initialValue: item.metadata.profileUsed)
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Full-screen zoomable photo
            Image(uiImage: displayedImage)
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
                        if item.metadata.ultraHDRActive {
                            badge("Ultra HDR", color: PixelTheme.accentPrimary)
                        }
                        if item.metadata.superResActive {
                            badge("Super Res", color: PixelTheme.pixelGold)
                        }
                        if item.metadata.rawSaved {
                            badge("DNG + HEIF", color: PixelTheme.pixelGreen)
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

                // Bottom Computational Telemetry + Live Profile Re-Render Strip
                VStack(spacing: 12) {
                    if showTelemetry {
                        telemetryCard
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    }

                    // Instant Non-Destructive Pixel Look Re-Renderer
                    VStack(alignment: .leading, spacing: 8) {
                        Text("RE-RENDER FROM LINEAR HDR+ RAW")
                            .font(.system(size: 10, weight: .bold, design: .rounded))
                            .foregroundColor(PixelTheme.onSurfaceVariant)
                            .padding(.horizontal, 16)

                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 8) {
                                ForEach(PixelLookProfile.allCases.filter { $0 != .custom }) { profile in
                                    let selected = activeProfile == profile
                                    Button {
                                        PixelHaptics.tick()
                                        activeProfile = profile
                                        if let rerendered = viewModel.rerenderPhoto(item, withProfile: profile) {
                                            displayedImage = rerendered
                                        }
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
                    .padding(.vertical, 10)
                    .background(PixelTheme.surfaceLow.opacity(0.92), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
                    .padding(.horizontal, 12)
                }
                .padding(.bottom, 16)
            }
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
                Text("\(m.processingTimeMs) ms")
                    .font(PixelTheme.monoTelemetryFont(11))
                    .foregroundColor(PixelTheme.accentPrimary)
            }

            HStack(spacing: 14) {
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
                .font(PixelTheme.monoTelemetryFont(11))
                .foregroundColor(PixelTheme.onSurface)
        }
    }

    private func badge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .heavy, design: .rounded))
            .foregroundColor(.black)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(color, in: Capsule())
    }
}
