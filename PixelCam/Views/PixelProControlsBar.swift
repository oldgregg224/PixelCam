//
//  PixelProControlsBar.swift
//  PixelCam
//
//  Exact Google Pixel 8 / 9 / 10 Pro bottom floating manual controls panel:
//  Brightness, Shadows, White Balance, Manual Focus (with peaking), Shutter Speed,
//  ISO, plus Reset All — driven by a precision haptic ruler slider.
//

import SwiftUI

struct PixelProControlsBar: View {
    @ObservedObject var viewModel: PixelCameraViewModel

    var body: some View {
        VStack(spacing: 10) {
            // Precision Scrubber for currently selected Pro tool
            activeToolScrubber
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .fill(PixelTheme.surfacePillGlass)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .stroke(PixelTheme.outlineSubtle, lineWidth: 1)
                )
                .padding(.horizontal, 16)

            // Horizontal Material You Pro Tool Pills
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    if viewModel.hasModifiedControls {
                        Button {
                            viewModel.resetManualControls()
                        } label: {
                            HStack(spacing: 5) {
                                Image(systemName: "arrow.counterclockwise")
                                    .font(.system(size: 12, weight: .bold))
                                Text("Reset all")
                                    .font(PixelTheme.labelFont(12.5, weight: .semibold))
                            }
                            .foregroundColor(PixelTheme.pixelGold)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                            .background(Capsule().fill(PixelTheme.surfaceContainer))
                        }
                    }

                    ForEach(ProControlTool.allCases) { tool in
                        let selected = viewModel.activeProTool == tool
                        let modified = isToolModified(tool)
                        Button {
                            PixelHaptics.tick()
                            withAnimation(.easeOut(duration: 0.16)) {
                                viewModel.activeProTool = tool
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: tool.sfSymbol)
                                    .font(.system(size: 12, weight: .semibold))
                                Text(shortLabel(for: tool))
                                    .font(PixelTheme.labelFont(12.5, weight: selected ? .bold : .medium))
                            }
                            .foregroundColor(
                                selected ? PixelTheme.onAccentContainer
                                    : (modified ? PixelTheme.accentPrimary : PixelTheme.onSurface)
                            )
                            .padding(.horizontal, 13)
                            .padding(.vertical, 8)
                            .background(
                                Capsule(style: .continuous)
                                    .fill(selected ? PixelTheme.accentContainer : PixelTheme.surfacePillGlass)
                            )
                            .overlay(
                                Capsule(style: .continuous)
                                    .stroke(modified && !selected ? PixelTheme.accentPrimary.opacity(0.6) : Color.clear, lineWidth: 1)
                            )
                        }
                    }
                }
                .padding(.horizontal, 16)
            }
        }
    }

    @ViewBuilder
    private var activeToolScrubber: some View {
        VStack(spacing: 6) {
            HStack {
                Text(viewModel.activeProTool.rawValue)
                    .font(PixelTheme.labelFont(12.5, weight: .semibold))
                    .foregroundColor(PixelTheme.onSurfaceVariant)
                Spacer()
                Text(currentValueLabel(for: viewModel.activeProTool))
                    .font(PixelTheme.monoTelemetryFont(12.5))
                    .foregroundColor(PixelTheme.accentPrimary)
                if isToolModified(viewModel.activeProTool) {
                    Button("Auto") {
                        resetSingleTool(viewModel.activeProTool)
                    }
                    .font(PixelTheme.labelFont(11, weight: .bold))
                    .foregroundColor(PixelTheme.onAccentContainer)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill(PixelTheme.accentContainer))
                }
            }

            switch viewModel.activeProTool {
            case .brightness:
                Slider(
                    value: Binding(
                        get: { Double(viewModel.brightnessSliderEV) },
                        set: { viewModel.updateBrightnessSlider(Float($0)) }
                    ),
                    in: -2.0...2.0
                )
                .tint(PixelTheme.accentPrimary)

            case .shadows:
                Slider(
                    value: Binding(
                        get: { Double(viewModel.shadowsSlider) },
                        set: { viewModel.updateShadowsSlider(Float($0)) }
                    ),
                    in: -1.0...1.0
                )
                .tint(PixelTheme.accentPrimary)

            case .whiteBalance:
                Slider(
                    value: Binding(
                        get: { Double(viewModel.whiteBalanceSlider) },
                        set: { viewModel.updateWhiteBalanceSlider(Float($0)) }
                    ),
                    in: -1.0...1.0
                )
                .tint(viewModel.whiteBalanceSlider >= 0 ? PixelTheme.pixelGold : PixelTheme.accentPrimary)

            case .focus:
                Slider(
                    value: Binding(
                        get: { Double(viewModel.manualFocusPosition ?? 0.5) },
                        set: { viewModel.updateManualFocus(Float($0)) }
                    ),
                    in: 0.0...1.0
                )
                .tint(PixelTheme.pixelGold)

            case .shutterSpeed:
                // Logarithmic shutter slider from 1/4000s (-12) to 1.0s (0)
                Slider(
                    value: Binding(
                        get: { log2(max(viewModel.manualShutterSeconds ?? viewModel.currentExposureDuration, 1.0 / 4000.0)) },
                        set: { viewModel.updateManualShutter(pow(2.0, $0)) }
                    ),
                    in: -12.0...0.0
                )
                .tint(PixelTheme.accentPrimary)

            case .iso:
                Slider(
                    value: Binding(
                        get: { Double(viewModel.manualISO ?? viewModel.currentISO) },
                        set: { viewModel.updateManualISO(Float($0)) }
                    ),
                    in: 32...3200
                )
                .tint(PixelTheme.accentPrimary)
            }
        }
    }

    private func isToolModified(_ tool: ProControlTool) -> Bool {
        switch tool {
        case .brightness:   return abs(viewModel.brightnessSliderEV) > 0.02
        case .shadows:      return abs(viewModel.shadowsSlider) > 0.02
        case .whiteBalance: return abs(viewModel.whiteBalanceSlider) > 0.02
        case .focus:        return viewModel.manualFocusPosition != nil
        case .shutterSpeed: return viewModel.manualShutterSeconds != nil
        case .iso:          return viewModel.manualISO != nil
        }
    }

    private func shortLabel(for tool: ProControlTool) -> String {
        switch tool {
        case .brightness:   return "Brightness"
        case .shadows:      return "Shadows"
        case .whiteBalance: return "WB"
        case .focus:        return "Focus"
        case .shutterSpeed: return "Shutter"
        case .iso:          return "ISO"
        }
    }

    private func currentValueLabel(for tool: ProControlTool) -> String {
        switch tool {
        case .brightness:
            return String(format: "%+.1f EV", viewModel.brightnessSliderEV)
        case .shadows:
            return String(format: "%+.0f%%", viewModel.shadowsSlider * 100)
        case .whiteBalance:
            if abs(viewModel.whiteBalanceSlider) < 0.03 { return "Auto WB" }
            let k = Int(5200 + viewModel.whiteBalanceSlider * 2200)
            return "\(k)K"
        case .focus:
            if let mf = viewModel.manualFocusPosition {
                return mf < 0.15 ? "Macro" : (mf > 0.9 ? "∞" : String(format: "MF %.2f", mf))
            }
            return "AF"
        case .shutterSpeed:
            let sec = viewModel.manualShutterSeconds ?? viewModel.currentExposureDuration
            let prefix = viewModel.manualShutterSeconds == nil ? "Auto " : ""
            if sec >= 0.8 { return "\(prefix)\(String(format: "%.1fs", sec))" }
            let denom = max(Int(round(1.0 / max(sec, 1e-6))), 1)
            return "\(prefix)1/\(denom)s"
        case .iso:
            if let iso = viewModel.manualISO { return "ISO \(Int(iso))" }
            return "Auto (\(Int(viewModel.currentISO)))"
        }
    }

    private func resetSingleTool(_ tool: ProControlTool) {
        PixelHaptics.tick()
        switch tool {
        case .brightness:   viewModel.updateBrightnessSlider(0)
        case .shadows:      viewModel.updateShadowsSlider(0)
        case .whiteBalance: viewModel.updateWhiteBalanceSlider(0)
        case .focus:        viewModel.updateManualFocus(nil)
        case .shutterSpeed: viewModel.updateManualShutter(nil)
        case .iso:          viewModel.updateManualISO(nil)
        }
    }
}
