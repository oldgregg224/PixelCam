//
//  PixelSettingsView.swift
//  PixelCam
//
//  Complete Google Pixel Camera Settings screen + "Better than GCam" LibPatcher Pro
//  Computational Tuning Studio with shareable JSON config Import & Export.
//

import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct PixelSettingsView: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    @ObservedObject var settings: PixelSettingsStore
    @Environment(\.dismiss) private var dismiss

    @State private var showResetAlert = false
    @State private var showConfigSheet = false
    @State private var showCoreMLImporter = false
    @State private var coreMLImportMessage: String?
    @State private var configTextBuffer = ""
    @State private var configFeedbackMessage: String?

    var body: some View {
        NavigationStack {
            List {
                // MARK: - On-Device Pixel Neural AI (Apple Neural Engine + MPSGraph)
                Section {
                    Toggle("Pixel AI Post-Enhancement", isOn: $settings.neuralAI.enabled)

                    if settings.neuralAI.enabled {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("AI Enhancement Strength")
                                    .font(PixelTheme.labelFont(14, weight: .medium))
                                Spacer()
                                Text("\(Int(round(settings.neuralAI.strength * 100)))%")
                                    .font(PixelTheme.monoTelemetryFont(12))
                                    .foregroundColor(PixelTheme.pixelGold)
                            }
                            Slider(
                                value: Binding(
                                    get: { Double(settings.neuralAI.strength) },
                                    set: { settings.neuralAI.strength = Float($0) }
                                ),
                                in: 0.1...1.0
                            )
                            .tint(PixelTheme.pixelGold)
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Neural Detail Recovery (PixelDetailNet)")
                                    .font(PixelTheme.labelFont(14, weight: .medium))
                                Spacer()
                                Text("\(Int(round(settings.neuralAI.neuralDetailBoost * 100)))%")
                                    .font(PixelTheme.monoTelemetryFont(12))
                                    .foregroundColor(PixelTheme.accentPrimary)
                            }
                            Slider(
                                value: Binding(
                                    get: { Double(settings.neuralAI.neuralDetailBoost) },
                                    set: { settings.neuralAI.neuralDetailBoost = Float($0) }
                                ),
                                in: 0.0...1.0
                            )
                            .tint(PixelTheme.accentPrimary)
                        }

                        Toggle("NAFNet-SIDD Neural Denoise (ANE)", isOn: $settings.neuralAI.nafnetDenoiseEnabled)
                        if settings.neuralAI.nafnetDenoiseEnabled {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Neural Denoise Strength")
                                        .font(PixelTheme.labelFont(13.5, weight: .medium))
                                    Spacer()
                                    Text("\(Int(round(settings.neuralAI.nafnetDenoiseStrength * 100)))%")
                                        .font(PixelTheme.monoTelemetryFont(12))
                                        .foregroundColor(PixelTheme.accentPrimary)
                                }
                                Slider(
                                    value: Binding(
                                        get: { Double(settings.neuralAI.nafnetDenoiseStrength) },
                                        set: { settings.neuralAI.nafnetDenoiseStrength = Float($0) }
                                    ),
                                    in: 0.15...1.0
                                )
                                .tint(PixelTheme.accentPrimary)
                            }
                        }

                        Toggle("NAFNet-GoPro Face Unblur (1:1 ANE)", isOn: $settings.neuralAI.nafnetFaceUnblurEnabled)
                        Toggle("NAFNet Full-Frame Motion Deblur", isOn: $settings.neuralAI.nafnetFullDeblurEnabled)

                        if settings.neuralAI.nafnetFaceUnblurEnabled || settings.neuralAI.nafnetFullDeblurEnabled {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Neural Deblur Strength")
                                        .font(PixelTheme.labelFont(13.5, weight: .medium))
                                    Spacer()
                                    Text("\(Int(round(settings.neuralAI.nafnetDeblurStrength * 100)))%")
                                        .font(PixelTheme.monoTelemetryFont(12))
                                        .foregroundColor(PixelTheme.pixelGold)
                                }
                                Slider(
                                    value: Binding(
                                        get: { Double(settings.neuralAI.nafnetDeblurStrength) },
                                        set: { settings.neuralAI.nafnetDeblurStrength = Float($0) }
                                    ),
                                    in: 0.2...1.0
                                )
                                .tint(PixelTheme.pixelGold)
                            }
                        }

                        Picker("ANE Restoration Quality", selection: $settings.neuralAI.qualityTier) {
                            ForEach(NeuralQualityTier.allCases) { tier in
                                Text(tier.rawValue).tag(tier)
                            }
                        }

                        Toggle("Portrait Light (Backlit Face Relight)", isOn: $settings.neuralAI.faceRelighting)
                        Toggle("Semantic Sky & Scene AI", isOn: $settings.neuralAI.skyAndSceneAI)
                        Toggle("Salient Subject Clarity Pop", isOn: $settings.neuralAI.subjectPop)

                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Active Neural Engine")
                                    .font(PixelTheme.labelFont(13.5, weight: .medium))
                                Text(viewModel.activeNeuralEngineDisplayName)
                                    .font(.caption)
                                    .foregroundColor(PixelTheme.pixelGold)
                            }
                            Spacer()
                            if viewModel.customAIModelName != nil {
                                Button("Reset") {
                                    viewModel.removeCustomCoreMLModel()
                                }
                                .font(.caption.bold())
                            } else {
                                Button("Import Core ML") {
                                    showCoreMLImporter = true
                                }
                                .font(.caption.bold())
                                .foregroundColor(PixelTheme.accentPrimary)
                            }
                        }

                        if let msg = coreMLImportMessage {
                            Text(msg)
                                .font(.caption)
                                .foregroundColor(PixelTheme.pixelGreen)
                        }
                    }
                } header: {
                    Text("PIXEL NEURAL AI (NAFNET + APPLE ANE)")
                } footer: {
                    Text("Pairs pretrained Core ML NAFNet-SIDD (smartphone denoise) & NAFNet-GoPro (1:1 Face Unblur) with Apple Neural Engine semantic segmentation (Portrait Light, Sky, Subject) 100% on-device.")
                }

                // MARK: - Pixel Computational Engine ("Better than GCam")
                Section {
                    NavigationLink {
                        LibPatcherTuningView(settings: settings, onChange: { viewModel.syncLivePreviewParams() })
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "wand.and.stars")
                                .font(.system(size: 18))
                                .foregroundColor(PixelTheme.accentPrimary)
                                .frame(width: 32, height: 32)
                                .background(Circle().fill(PixelTheme.accentContainer))
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Pixel Engine & LibPatcher Pro")
                                    .font(PixelTheme.labelFont(15, weight: .semibold))
                                    .foregroundColor(PixelTheme.onSurface)
                                Text("\(settings.lookProfile.rawValue) • \(settings.libPatcher.frameCount) frames")
                                    .font(PixelTheme.labelFont(12.5, weight: .regular))
                                    .foregroundColor(PixelTheme.accentPrimary)
                            }
                        }
                        .padding(.vertical, 4)
                    }

                    Picker("Rendering Profile", selection: Binding(
                        get: { settings.lookProfile },
                        set: {
                            settings.applyProfile($0)
                            viewModel.syncLivePreviewParams()
                        }
                    )) {
                        ForEach(PixelLookProfile.allCases) { profile in
                            Text(profile.rawValue).tag(profile)
                        }
                    }

                    Picker("HDR+ Pipeline", selection: $settings.hdrPlusMode) {
                        ForEach(HDRPlusMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }

                    Button {
                        if let data = try? settings.exportConfigJSON(),
                           let str = String(data: data, encoding: .utf8) {
                            configTextBuffer = str
                            showConfigSheet = true
                        }
                    } label: {
                        Label("Import / Export .pixelcfg Config", systemImage: "square.and.arrow.up.on.square")
                            .foregroundColor(PixelTheme.accentPrimary)
                    }
                } header: {
                    Text("PIXEL COMPUTATIONAL ENGINE")
                } footer: {
                    Text(settings.lookProfile.summary)
                }

                // MARK: - General (Exact Pixel Camera Hierarchy)
                Section("GENERAL") {
                    Toggle("Save location", isOn: $settings.saveLocation)
                    Toggle("Camera sounds", isOn: $settings.cameraSounds)
                    Toggle("Framing hints & horizon level", isOn: $settings.showFramingHints)

                    Picker("Grid type", selection: $settings.gridType) {
                        ForEach(GridTypeOption.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }

                    Picker("Volume key action", selection: $settings.volumeKeyAction) {
                        ForEach(VolumeKeyAction.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }

                    Picker("Double-tap action", selection: $settings.doubleTapAction) {
                        ForEach(DoubleTapAction.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }
                }

                // MARK: - Composition & Photo (Exact Pixel Camera Advanced)
                Section("COMPOSITION & PHOTO") {
                    Toggle("Ultra HDR (ISO 21496-1 Gain Map)", isOn: $settings.ultraHDREnabled)
                    Toggle("Rich color in photos (Display P3)", isOn: $settings.richColorP3)
                    Toggle("Save HEIF (High Efficiency)", isOn: $settings.saveHEIF)
                    Toggle("Super Res Zoom (Multi-frame Sabre)", isOn: $settings.superResZoomEnabled)
                    Toggle("Astrophotography in Night Sight", isOn: $settings.enableAstrophotography)
                    Toggle("Save selfie as previewed (Mirror)", isOn: $settings.mirrorFrontCamera)
                    Toggle("Timer light & haptics", isOn: $settings.timerLightAndHaptics)
                }

                // MARK: - Pro Controls (Pixel 8/9/10 Pro + Better than GCam Overlays)
                Section("PRO CONTROLS") {
                    Toggle("Enable Pro manual controls", isOn: $settings.enableProControls)

                    Picker("Resolution", selection: $settings.resolution) {
                        ForEach(ResolutionOption.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }
                    .disabled(!viewModel.capabilities.supports48MP)

                    Picker("RAW / JPEG control", selection: $settings.rawOutput) {
                        ForEach(RawOutputOption.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }

                    Picker("Lens selection", selection: $settings.lensSelection) {
                        ForEach(LensSelectionOption.allCases, id: \.self) { opt in
                            Text(opt.rawValue).tag(opt)
                        }
                    }

                    Toggle("Live RGB Histogram", isOn: $settings.showLiveHistogram)
                    Toggle("Focus Peaking overlay", isOn: Binding(
                        get: { settings.showFocusPeaking },
                        set: {
                            settings.showFocusPeaking = $0
                            viewModel.syncLivePreviewParams()
                        }
                    ))
                    Toggle("Highlight Clipping Zebras", isOn: Binding(
                        get: { settings.showExposureZebras },
                        set: {
                            settings.showExposureZebras = $0
                            viewModel.syncLivePreviewParams()
                        }
                    ))
                }

                // MARK: - Hardware Diagnostics & Reset
                Section("DEVICE HARDWARE") {
                    HStack {
                        Text("Detected Sensors")
                        Spacer()
                        Text(viewModel.capabilities.deviceSummary)
                            .font(.caption)
                            .foregroundColor(PixelTheme.onSurfaceVariant)
                    }
                    HStack {
                        Text("Bypass Apple Smart HDR")
                        Spacer()
                        Text("Active (14-bit Bayer RAW)")
                            .font(.caption.bold())
                            .foregroundColor(PixelTheme.pixelGreen)
                    }
                    Button("Reset all PixelCam settings", role: .destructive) {
                        showResetAlert = true
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(PixelTheme.surfaceLowest)
            .navigationTitle("Camera settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                        .foregroundColor(PixelTheme.accentPrimary)
                }
            }
            .alert("Reset all settings?", isPresented: $showResetAlert) {
                Button("Cancel", role: .cancel) {}
                Button("Reset", role: .destructive) {
                    settings.resetAllSettings()
                    viewModel.syncLivePreviewParams()
                }
            } message: {
                Text("Restores all Pixel Camera settings and LibPatcher curves to Pixel 9/10 Modern defaults.")
            }
            .sheet(isPresented: $showConfigSheet) {
                PixelConfigTransferSheet(
                    jsonText: $configTextBuffer,
                    feedback: $configFeedbackMessage,
                    onImport: { text in
                        guard let data = text.data(using: .utf8) else { return }
                        do {
                            let imported = try settings.importConfigJSON(data)
                            viewModel.syncLivePreviewParams()
                            configFeedbackMessage = "Imported '\(imported.profileName)' successfully!"
                        } catch {
                            configFeedbackMessage = "Invalid config JSON: \(error.localizedDescription)"
                        }
                    }
                )
            }
            .fileImporter(
                isPresented: $showCoreMLImporter,
                allowedContentTypes: [.item, .package, .folder],
                allowsMultipleSelection: false
            ) { result in
                switch result {
                case .success(let urls):
                    if let url = urls.first {
                        do {
                            try viewModel.importCustomCoreMLModel(from: url)
                            coreMLImportMessage = "Loaded Core ML model on ANE!"
                        } catch {
                            coreMLImportMessage = "Failed to load model: \(error.localizedDescription)"
                        }
                    }
                case .failure(let err):
                    coreMLImportMessage = err.localizedDescription
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}

// MARK: - LibPatcher Pro Tuning Studio ("Better than GCam")

struct LibPatcherTuningView: View {
    @ObservedObject var settings: PixelSettingsStore
    let onChange: () -> Void

    var body: some View {
        List {
            Section("BURST & EXPOSURE STRATEGY") {
                Stepper(
                    "HDR+ Merge Frames: \(settings.libPatcher.frameCount)",
                    value: $settings.libPatcher.frameCount,
                    in: 5...30
                )
                sliderRow(
                    title: "Highlight Protection EV",
                    value: $settings.libPatcher.highlightProtectEV,
                    range: -2.0...0.0,
                    format: "%.2f EV"
                )
                sliderRow(
                    title: "Super Res Sabre Sharpness",
                    value: $settings.libPatcher.superResSharpness,
                    range: 0.5...2.0,
                    format: "%.2fx"
                )
            }

            Section("PIXEL TONE MAPPING & CONTRAST") {
                sliderRow(
                    title: "Laplacian Local Tone Fusion",
                    value: $settings.libPatcher.localToneStrength,
                    range: 0.0...1.0,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Shadow Lift Virtual Gain",
                    value: $settings.libPatcher.shadowLiftGain,
                    range: 1.5...7.0,
                    format: "%.1fx"
                )
                sliderRow(
                    title: "Deep Shadow Black Point",
                    value: $settings.libPatcher.blackPoint,
                    range: 0.0...0.06,
                    format: "%.3f"
                )
                sliderRow(
                    title: "Pixel Filmic S-Curve",
                    value: $settings.libPatcher.sCurveStrength,
                    range: 0.0...1.0,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Micro-Contrast / Dehaze Pop",
                    value: $settings.libPatcher.microContrast,
                    range: 0.0...0.65,
                    format: "%.0f%%",
                    multiplier: 100
                )
            }

            Section("DETAIL, DENOISE & NATURAL GRAIN") {
                sliderRow(
                    title: "Halo-Free Sharpness",
                    value: $settings.libPatcher.sharpenAmount,
                    range: 0.0...1.2,
                    format: "%.2f"
                )
                sliderRow(
                    title: "Sharpness Noise Coring",
                    value: $settings.libPatcher.sharpenThreshold,
                    range: 0.004...0.035,
                    format: "%.3f"
                )
                sliderRow(
                    title: "Luma Denoise (Keep low for texture)",
                    value: $settings.libPatcher.lumaDenoise,
                    range: 0.0...0.85,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Chroma Color-Noise Removal",
                    value: $settings.libPatcher.chromaDenoise,
                    range: 0.0...1.2,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Organic Film Grain",
                    value: $settings.libPatcher.grainAmount,
                    range: 0.0...0.025,
                    format: "%.3f"
                )
            }

            Section("COLOR SCIENCE, AWB & REAL TONE") {
                sliderRow(
                    title: "Pixel Neutral-Cool AWB Shift",
                    value: $settings.libPatcher.wbCoolBias,
                    range: -0.2...0.25,
                    format: "%+.2f"
                )
                sliderRow(
                    title: "Real Tone Skin Protection",
                    value: $settings.libPatcher.realToneStrength,
                    range: 0.0...1.0,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Global Saturation",
                    value: $settings.libPatcher.saturation,
                    range: 0.7...1.35,
                    format: "%.2fx"
                )
                sliderRow(
                    title: "Sky & Foliage Vibrance",
                    value: $settings.libPatcher.vibrance,
                    range: 0.0...0.40,
                    format: "%.0f%%",
                    multiplier: 100
                )
                sliderRow(
                    title: "Ultra HDR Peak Headroom",
                    value: $settings.libPatcher.ultraHDRHeadroom,
                    range: 1.0...3.5,
                    format: "%.1f stops"
                )
            }
        }
        .scrollContentBackground(.hidden)
        .background(PixelTheme.surfaceLowest)
        .navigationTitle("LibPatcher Pro")
        .onChange(of: settings.libPatcher) { _, _ in onChange() }
    }

    private func sliderRow(
        title: String,
        value: Binding<Float>,
        range: ClosedRange<Float>,
        format: String,
        multiplier: Float = 1.0
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(PixelTheme.labelFont(13.5, weight: .medium))
                Spacer()
                Text(String(format: format, value.wrappedValue * multiplier))
                    .font(PixelTheme.monoTelemetryFont(12))
                    .foregroundColor(PixelTheme.accentPrimary)
            }
            Slider(
                value: Binding(
                    get: { Double(value.wrappedValue) },
                    set: { value.wrappedValue = Float($0) }
                ),
                in: Double(range.lowerBound)...Double(range.upperBound)
            )
            .tint(PixelTheme.accentPrimary)
        }
        .padding(.vertical, 2)
    }
}

// MARK: - Shareable .pixelcfg JSON Transfer Sheet

private struct PixelConfigTransferSheet: View {
    @Binding var jsonText: String
    @Binding var feedback: String?
    let onImport: (String) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                Text("Copy this JSON to share your exact PixelCam LibPatcher tuning, or paste a friend's config below and tap Import.")
                    .font(PixelTheme.labelFont(13, weight: .regular))
                    .foregroundColor(PixelTheme.onSurfaceVariant)
                    .padding(.horizontal)

                TextEditor(text: $jsonText)
                    .font(.system(size: 12, design: .monospaced))
                    .scrollContentBackground(.hidden)
                    .padding(10)
                    .background(RoundedRectangle(cornerRadius: 14).fill(PixelTheme.surfaceLow))
                    .padding(.horizontal)

                if let feedback {
                    Text(feedback)
                        .font(PixelTheme.labelFont(12.5, weight: .semibold))
                        .foregroundColor(PixelTheme.pixelGreen)
                }

                HStack(spacing: 12) {
                    Button {
                        UIPasteboard.general.string = jsonText
                        feedback = "Copied .pixelcfg JSON to clipboard!"
                    } label: {
                        Label("Copy Config", systemImage: "doc.on.doc")
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .background(Capsule().fill(PixelTheme.surfaceContainer))
                    }

                    Button {
                        onImport(jsonText)
                    } label: {
                        Label("Apply Config", systemImage: "checkmark.circle.fill")
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 12)
                            .foregroundColor(PixelTheme.onAccentContainer)
                            .background(Capsule().fill(PixelTheme.accentContainer))
                    }
                }
                .padding(.horizontal)
                .padding(.bottom)
            }
            .padding(.top)
            .background(PixelTheme.surfaceLowest.ignoresSafeArea())
            .navigationTitle("PixelCam Config")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Close") { dismiss() }
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
