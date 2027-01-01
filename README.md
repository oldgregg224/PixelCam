# PixelCam for iOS

A native iOS **Google Pixel Camera (9.x Material You)** experience engineered from the ground up in **SwiftUI, AVFoundation, and Metal Compute Shaders** to bypass Apple's Smart HDR / Deep Fusion pipeline and render photos with authentic **Google HDR+ computational photography**—plus **LibPatcher Pro** capabilities that go beyond GCam.

---

## Why iPhone Photos Don't Look Like Pixel Photos (And How PixelCam Solves It)

Stock iPhone photos pass through Apple's Deep Fusion / Smart HDR pipeline, which tends to:
- Oversharpen edges with thick white halos
- Smooth fine texture into waxy/watercolor noise reduction
- Lift shadows too aggressively (flat contrast) and lean warm/yellow indoors

**PixelCam bypasses Apple's ISP completely** by capturing **unprocessed 14-bit Bayer RAW multi-frame bursts** (`AVCapturePhotoOutput.isBayerRAWPixelFormat`) and running a custom **Metal GPU computational pipeline** modeled directly on Google Research's published algorithms:

1. **Underexposed Highlight-Anchor Burst Strategy (Hasinoff et al. HDR+)**: Captures multi-frame Bayer RAW brackets with slightly underexposed anchor frames (preserving skies, neon signs, and bright highlights) plus `0 EV` shadow frames.
2. **4-Level Gaussian Pyramid Coarse-to-Fine Tile Alignment**: Aligns 16×16 tiles across a 4-level pyramid in Metal with 2D quadratic parabolic sub-pixel refinement.
3. **Noise-Adaptive Wiener/Tukey Temporal Merge**: Uses an ISO-calibrated shot+read noise model ($\sigma^2 = \alpha I + \beta$) to merge static details (boosting SNR by $+10\log_{10}N\text{ dB}$) while rejecting moving subjects without ghosting.
4. **Handheld Multi-Frame Super-Resolution (Sabre / Wronski et al.)**: Automatically engages at `>= 1.5x` zoom, splatting sub-pixel Bayer samples with gradient-aligned anisotropic Gaussian kernels onto a 2× grid for crisp Super Res Zoom detail without AI hallucination.
5. **Malvar-He-Cutler Gradient Demosaic + Grain-Preserving YCbCr Denoise**: Cleans color noise deeply while preserving natural luminance micro-texture and fine photographic grain.
6. **Pixel Neutral AWB + Real Tone Skin Science**: Applies calibrated sensor color matrices with a neutral-cool AWB shift and melanin-accurate skin-hue protection.
7. **6-Level Multi-Scale Laplacian Pyramid Exposure Fusion + Pixel S-Curve**: Synthesizes highlight-safe and shadow-lifted virtual exposures and blends them across a 6-level Laplacian pyramid—delivering Pixel's iconic punchy local micro-contrast, deep crisp blacks, and halo-free sharpness.
8. **True ISO 21496-1 Ultra HDR Gain Map**: Computes a real linear HDR gain map and embeds it natively in HEIF/JPEG via iOS 17's `CIImageRepresentationOption.hdrGainMapImage`.

---

## Authentic Pixel Camera 9.x UI & Features

- **Exact Material You Dark Tonal UI**: Pitch-black canvas, Sky Blue tonal pills, Pixel Gold Night Sight/Astro/Leveler highlights, and Google Sans–inspired rounded typography.
- **On-Viewfinder Pixel Sliders**: Tap anywhere to reveal the iconic right-side **Brightness**, **Shadows**, and **White Balance** sliders + **AE/AF Lock** and **Reset**.
- **Full Mode Carousel & Photo/Video Switch**:
  - *Photo*: **Action Pan**, **Long Exposure**, **Portrait** (LiDAR/Disparity + Hair Matte optical bokeh), **Photo** (HDR+ / HDR+ Enhanced), **Night Sight** (auto-triggers **Astrophotography** when gyroscope detects a tripod), **Panorama**.
  - *Video*: **Video** (4K HDR stabilized), **Pan**, **Slow Motion**, **Time Lapse**.
- **Pixel 8/9/10 Pro Quick Settings Drawer** (*General* & *Pro* tabs) + **Pro Manual Controls Bar** (Brightness, Shadows, WB, Manual Focus with Focus Peaking, Shutter Speed, ISO).
- **Better-than-GCam LibPatcher Pro Studio**:
  - Switch instantly between **Pixel 9/10 Modern**, **Pixel 4/5 Classic (Marc Levoy look)**, **Pixel 2 XL Iconic**, **Natural Film RAW**, or tune all **18 GPU parameters** live.
  - Import & export shareable `.pixelcfg` JSON configs.
  - Non-destructive **Photo Reviewer**: inspect HDR+ frame count & SNR telemetry and re-render shots in `< 80 ms` from the cached linear RAW texture with any Pixel profile.

---

## Building & Installing on Your iPhone

### Option A: Open Directly in Xcode on Mac (Recommended)
1. Copy the `PixelCam/` folder to your Mac and open `PixelCam.xcodeproj` in **Xcode 15.4 or newer** (iOS 17+ SDK).
2. Select the **PixelCam** target → **Signing & Capabilities** → choose your Apple ID Personal Team (free Apple Developer account works!) and change Bundle Identifier if needed (e.g., `com.yourname.pixelcam`).
3. Connect your iPhone (iOS 17.0+), select it as the run destination, and press **⌘R**.

### Option B: Build an Unsigned `.ipa` via GitHub Actions (No Mac Required)
1. Push this folder to a GitHub repository.
2. Open the **Actions** tab → run **Build iOS App & Unsigned IPA**.
3. Download the `PixelCam-unsigned-ipa` artifact and sideload it onto your iPhone using **AltStore**, **SideStore**, or **Sideloadly**.

> **Note on iOS Simulator**: Metal shaders and UI tests build and run on iOS Simulator, while real 14-bit Bayer RAW multi-frame camera capture requires a physical iPhone (iPhone 12 through iPhone 17 Pro; 48MP Bayer RAW & LiDAR auto-enable on Pro models).
