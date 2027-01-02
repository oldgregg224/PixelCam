//
//  PixelQuickSettingsSheet.swift
//  PixelCam
//
//  Exact Google Pixel 8 / 9 / 10 Pro Quick Settings Drawer with Material You
//  rounded dark tonal styling and dual General / Pro tabs + "More settings".
//

import SwiftUI

struct PixelQuickSettingsSheet: View {
    @ObservedObject var viewModel: PixelCameraViewModel
    @ObservedObject var settings: PixelSettingsStore

    var body: some View {
        VStack(spacing: 16) {
            // Drag handle
            Capsule()
                .fill(Color.white.opacity(0.25))
                .frame(width: 38, height: 4)
                .padding(.top, 10)

            // Header: General | Pro Tabs + More Settings gear
            HStack {
                HStack(spacing: 4) {
                    tabPill(title: "General", index: 0)
                    tabPill(title: "Pro", index: 1)
                }
                .padding(4)
                .background(Capsule().fill(PixelTheme.surfaceLowest))

                Spacer()

                Button {
                    PixelHaptics.tick()
                    viewModel.showQuickSettings = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                        viewModel.showFullSettings = true
                    }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "gearshape")
                            .font(.system(size: 13, weight: .semibold))
                        Text("More settings")
                            .font(PixelTheme.labelFont(13, weight: .semibold))
                    }
                    .foregroundColor(PixelTheme.onAccentContainer)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(Capsule().fill(PixelTheme.accentContainer))
                }
            }
            .padding(.horizontal, 20)

            // Content Area
            if viewModel.quickSettingsTab == 0 {
                generalTabContent
            } else {
                proTabContent
            }
        }
        .padding(.bottom, 22)
        .background(
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .fill(PixelTheme.surfaceLow)
                .ignoresSafeArea(edges: .bottom)
        )
    }

    private func tabPill(title: String, index: Int) -> some View {
        let active = viewModel.quickSettingsTab == index
        return Button {
            PixelHaptics.tick()
            withAnimation(.spring(response: 0.24, dampingFraction: 0.85)) {
                viewModel.quickSettingsTab = index
            }
        } label: {
            Text(title)
                .font(PixelTheme.labelFont(13.5, weight: .semibold))
                .foregroundColor(active ? PixelTheme.onAccentContainer : PixelTheme.onSurfaceVariant)
                .padding(.horizontal, 18)
                .padding(.vertical, 8)
                .background(Capsule().fill(active ? PixelTheme.surfaceHigh : Color.clear))
        }
    }

    // MARK: - General Tab (Exact Pixel Camera Quick Settings Rows)

    private var generalTabContent: some View {
        VStack(spacing: 14) {
            quickRow(title: "Night Sight", icon: "moon.fill") {
                ForEach(AutoNightSightOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.autoNightSight == opt
                    ) { settings.autoNightSight = opt }
                }
            }

            quickRow(title: "Flash", icon: "bolt.fill") {
                ForEach(FlashOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.flash == opt
                    ) { settings.flash = opt }
                }
            }

            quickRow(title: "Timer", icon: "timer") {
                ForEach(TimerOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.label,
                        isSelected: settings.timer == opt
                    ) { settings.timer = opt }
                }
            }

            quickRow(title: "Top Shot", icon: "sparkles.rectangle.stack") {
                ForEach(TopShotOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.topShot == opt
                    ) { settings.topShot = opt }
                }
            }

            quickRow(title: "Ratio", icon: "aspectratio") {
                ForEach(AspectRatioOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.shortLabel,
                        isSelected: settings.aspectRatio == opt
                    ) { settings.aspectRatio = opt }
                }
            }

            quickRow(title: "Macro Focus", icon: "camera.macro") {
                ForEach(MacroFocusOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.macroFocus == opt
                    ) { settings.macroFocus = opt }
                }
            }
        }
        .padding(.horizontal, 20)
    }

    // MARK: - Pro Tab (Exact Pixel 8/9/10 Pro Quick Settings + Pixel Engine Switcher)

    private var proTabContent: some View {
        VStack(spacing: 14) {
            quickRow(title: "Resolution", icon: "square.grid.3x3.square") {
                ForEach(ResolutionOption.allCases, id: \.self) { opt in
                    let disabled = opt == .mp48 && !viewModel.capabilities.supports48MP
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.resolution == opt,
                        isDisabled: disabled
                    ) { settings.resolution = opt }
                }
            }

            quickRow(title: "RAW / JPEG", icon: "doc.richtext") {
                ForEach(RawOutputOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.rawOutput == opt
                    ) { settings.rawOutput = opt }
                }
            }

            quickRow(title: "Lens", icon: "camera.aperture") {
                ForEach(LensSelectionOption.allCases, id: \.self) { opt in
                    optionChip(
                        label: opt.rawValue,
                        isSelected: settings.lensSelection == opt
                    ) { settings.lensSelection = opt }
                }
            }

            quickRow(title: "HDR+ Engine", icon: "cpu") {
                optionChip(
                    label: "ZSL",
                    isSelected: settings.hdrPlusMode == .hdrPlusZSL
                ) { settings.hdrPlusMode = .hdrPlusZSL }
                optionChip(
                    label: "Enhanced RAW",
                    isSelected: settings.hdrPlusMode == .hdrPlusEnhanced
                ) { settings.hdrPlusMode = .hdrPlusEnhanced }
            }

            quickRow(title: "Pixel AI", icon: "sparkles") {
                optionChip(
                    label: "On (ANE)",
                    isSelected: settings.neuralAI.enabled
                ) { settings.neuralAI.enabled = true }
                optionChip(
                    label: "Off",
                    isSelected: !settings.neuralAI.enabled
                ) { settings.neuralAI.enabled = false }
            }

            // Quick Pixel Rendering Profile Switcher
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Image(systemName: "wand.and.stars")
                        .font(.system(size: 13))
                        .foregroundColor(PixelTheme.accentPrimary)
                    Text("Pixel Rendering Look")
                        .font(PixelTheme.labelFont(13.5, weight: .semibold))
                        .foregroundColor(PixelTheme.onSurface)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(PixelLookProfile.allCases) { profile in
                            optionChip(
                                label: profile.rawValue,
                                isSelected: settings.lookProfile == profile
                            ) {
                                settings.applyProfile(profile)
                                viewModel.syncLivePreviewParams()
                            }
                        }
                    }
                }
            }
            .padding(.top, 2)
        }
        .padding(.horizontal, 20)
    }

    private func quickRow<Content: View>(
        title: String,
        icon: String,
        @ViewBuilder chips: () -> Content
    ) -> some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                    .font(.system(size: 14))
                    .foregroundColor(PixelTheme.onSurfaceVariant)
                    .frame(width: 20)
                Text(title)
                    .font(PixelTheme.labelFont(14, weight: .medium))
                    .foregroundColor(PixelTheme.onSurface)
            }
            .frame(width: 118, alignment: .leading)

            Spacer(minLength: 4)

            HStack(spacing: 6) {
                chips()
            }
        }
    }

    private func optionChip(
        label: String,
        isSelected: Bool,
        isDisabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button {
            guard !isDisabled else { return }
            PixelHaptics.tick()
            action()
        } label: {
            Text(label)
                .font(PixelTheme.labelFont(12.5, weight: isSelected ? .semibold : .medium))
                .foregroundColor(
                    isDisabled ? PixelTheme.onSurfaceVariant.opacity(0.35)
                        : (isSelected ? PixelTheme.onAccentContainer : PixelTheme.onSurface)
                )
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(
                    Capsule(style: .continuous)
                        .fill(isSelected ? PixelTheme.accentContainer : PixelTheme.surfaceContainer)
                )
        }
        .disabled(isDisabled)
    }
}
