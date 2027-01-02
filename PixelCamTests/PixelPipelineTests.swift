//
//  PixelPipelineTests.swift
//  PixelCamTests
//
//  Unit tests validating PixelCam's LibPatcher presets, .pixelcfg JSON serialization,
//  HDR+ / Night Sight / Astrophotography burst planning, and Pixel filename formatting.
//

import XCTest
@testable import PixelCam

final class PixelPipelineTests: XCTestCase {

    func testPixelLookProfilesHaveDistinctRenderingSignatures() {
        let modern = PixelLookProfile.pixel9Modern.defaultTuning
        let classic = PixelLookProfile.pixel4Classic.defaultTuning
        let vintage = PixelLookProfile.pixel2Vintage.defaultTuning
        let natural = PixelLookProfile.naturalFilm.defaultTuning

        // Classic & Vintage Pixel looks feature deeper blacks and punchier S-curve than Modern / Natural
        XCTAssertGreaterThan(classic.blackPoint, modern.blackPoint)
        XCTAssertGreaterThan(vintage.sCurveStrength, classic.sCurveStrength)
        XCTAssertLessThan(natural.sharpenAmount, modern.sharpenAmount)
        // Modern Pixel prioritizes Real Tone skin preservation
        XCTAssertGreaterThan(modern.realToneStrength, vintage.realToneStrength)
    }

    @MainActor
    func testConfigJSONExportAndImportRoundTrip() throws {
        let store = PixelSettingsStore()
        store.resetAllSettings()
        store.applyProfile(.pixel4Classic)
        store.libPatcher.frameCount = 16
        store.libPatcher.microContrast = 0.48
        store.ultraHDREnabled = true

        let jsonData = try store.exportConfigJSON(name: "Night Street Custom")
        XCTAssertFalse(jsonData.isEmpty)

        store.resetAllSettings()
        XCTAssertEqual(store.libPatcher.frameCount, PixelLookProfile.pixel9Modern.defaultTuning.frameCount)

        let imported = try store.importConfigJSON(jsonData)
        XCTAssertEqual(imported.profileName, "Night Street Custom")
        XCTAssertEqual(store.libPatcher.frameCount, 16)
        XCTAssertEqual(store.libPatcher.microContrast, 0.48, accuracy: 0.001)
        XCTAssertTrue(store.ultraHDREnabled)
    }

    func testHDRPlusBurstPlanContainsUnderexposedHighlightAnchors() {
        let tuning = PixelLookProfile.pixel9Modern.defaultTuning
        let plan = BurstCapturePlan.plan(
            mode: .photo,
            hdrPlusMode: .hdrPlusEnhanced,
            tuning: tuning,
            currentISO: 100,
            isTripodStable: false,
            astroEnabled: true
        )

        XCTAssertEqual(plan.frameCount, tuning.frameCount)
        XCTAssertEqual(plan.evOffsets.count, tuning.frameCount)
        XCTAssertFalse(plan.isAstrophotography)
        XCTAssertTrue(plan.evOffsets.contains(where: { $0 < -0.5 }), "HDR+ must include underexposed anchor frames to prevent blown highlights")
        XCTAssertTrue(plan.evOffsets.contains(where: { abs($0) < 0.01 }), "HDR+ must include 0 EV frames for clean shadow SNR")
    }

    func testAstrophotographyTriggersOnlyWhenTripodStableInLowLight() {
        let tuning = PixelLookProfile.pixel9Modern.defaultTuning

        let handheldNight = BurstCapturePlan.plan(
            mode: .nightSight,
            hdrPlusMode: .nightSightStack,
            tuning: tuning,
            currentISO: 1600,
            isTripodStable: false,
            astroEnabled: true
        )
        XCTAssertFalse(handheldNight.isAstrophotography)

        let tripodAstro = BurstCapturePlan.plan(
            mode: .nightSight,
            hdrPlusMode: .nightSightStack,
            tuning: tuning,
            currentISO: 1600,
            isTripodStable: true,
            astroEnabled: true
        )
        XCTAssertTrue(tripodAstro.isAstrophotography)
        XCTAssertGreaterThanOrEqual(tripodAstro.frameCount, 15)
    }

    func testPixelFilenameFormattingMatchesGoogleConvention() {
        let date = Date(timeIntervalSince1970: 1_735_689_600) // 2025-01-01 00:00:00 UTC
        let stamp = PhotoOutputSaver.pixelTimestampFilename(date: date)
        XCTAssertEqual(stamp, "20250101_000000000")
    }

    @MainActor
    func testNeuralEnhancementConfigAndReportSummary() throws {
        let store = PixelSettingsStore()
        store.resetAllSettings()
        XCTAssertTrue(store.neuralAI.enabled)
        store.neuralAI.strength = 0.85
        store.neuralAI.faceRelighting = true

        let exported = try store.exportConfigJSON(name: "AI Portrait Profile")
        store.neuralAI.enabled = false
        store.neuralAI.strength = 0.2

        _ = try store.importConfigJSON(exported)
        XCTAssertTrue(store.neuralAI.enabled)
        XCTAssertEqual(store.neuralAI.strength, 0.85, accuracy: 0.001)

        let report = NeuralEnhanceReport(
            wasApplied: true,
            engineName: "NAFNet-SIDD + NAFNet-GoPro (ANE Ready)",
            detectedScenes: ["Sky", "Nature"],
            faceCount: 1,
            subjectSegmented: true,
            nafnetDenoised: true,
            faceUnblurCount: 1,
            inferenceTimeMs: 420,
            strengthApplied: 0.85
        )
        XCTAssertEqual(report.badgeSummary, "Face Unblur • NAFNet • Subject")
    }

    func testDigitalZoomCropAndSafeSuperResSizing() {
        // 1x optical: full uncropped 12MP sensor
        let crop1x = HDRPlusPipeline.digitalZoomCropRect(width: 4032, height: 3024, digitalZoom: 1.0)
        XCTAssertEqual(crop1x, CGRect(x: 0, y: 0, width: 4032, height: 3024))

        // 2x digital zoom on 12MP Wide: exact centered 2016x1512 ROI (even-aligned)
        let crop2x = HDRPlusPipeline.digitalZoomCropRect(width: 4032, height: 3024, digitalZoom: 2.0)
        XCTAssertEqual(crop2x, CGRect(x: 1008, y: 756, width: 2016, height: 1512))

        // Super-Res ON at 2x smoothly restores crisp 12MP (4032x3024) and NEVER exceeds 4032px wide (no 864MB OOM!)
        let sr2x = HDRPlusPipeline.superResOutputSize(
            croppedWidth: Int(crop2x.width),
            croppedHeight: Int(crop2x.height),
            digitalZoom: 2.0,
            superResEnabled: true
        )
        XCTAssertEqual(sr2x.width, 4032)
        XCTAssertEqual(sr2x.height, 3024)

        // Super-Res OFF at 2x keeps cropped native 2016x1512 dimensions
        let noSr2x = HDRPlusPipeline.superResOutputSize(
            croppedWidth: Int(crop2x.width),
            croppedHeight: Int(crop2x.height),
            digitalZoom: 2.0,
            superResEnabled: false
        )
        XCTAssertEqual(noSr2x.width, 2016)
        XCTAssertEqual(noSr2x.height, 1512)

        // Extreme digital zoom (30x) clamps safely to minimum valid even tileable dimensions (>= 256)
        let crop30x = HDRPlusPipeline.digitalZoomCropRect(width: 4032, height: 3024, digitalZoom: 30.0)
        XCTAssertGreaterThanOrEqual(crop30x.width, 256)
        XCTAssertGreaterThanOrEqual(crop30x.height, 256)
        XCTAssertEqual(Int(crop30x.width) % 2, 0)
        XCTAssertEqual(Int(crop30x.height) % 2, 0)
    }
}
