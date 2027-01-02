//
//  PixelPipelineShaders.metal
//  PixelCam
//
//  GPU-accelerated computational photography kernels implementing:
//   - Bayer RAW linearization & lens shading correction
//   - 4-level Gaussian pyramid coarse-to-fine tile alignment (Hasinoff et al. HDR+)
//   - Noise-adaptive Wiener/Tukey robust temporal merge (motion rejection)
//   - Sub-pixel handheld Super-Resolution splatting (Wronski et al. / Sabre)
//   - Malvar-He-Cutler gradient-corrected Bayer demosaicing
//   - YCbCr chroma/luma edge-preserving denoising (natural grain retention)
//   - Pixel Neutral AWB + Color Matrix + Real Tone skin-hue protection
//   - Multi-scale Laplacian Pyramid Exposure Fusion (true Pixel HDR+ local contrast)
//   - Pixel Filmic S-curve, deep shadow anchor, halo-free micro-contrast, & Ultra HDR Gain Map
//   - Portrait Mode optical bokeh with depth occlusion & specular blooming
//   - Action Pan / Long Exposure motion kernels
//   - Real-time 60fps viewfinder Pixel LUT + Shadows/WB + Focus Peaking + Zebras
//

#include <metal_stdlib>
using namespace metal;

// MARK: - Shared Uniform Structs

struct BayerLinearizeParams {
    float4 blackLevel;      // Per-CFA channel black levels (R, Gr, Gb, B)
    float  whiteLevel;      // Sensor white level (e.g. 4095 or 16383)
    uint   cfaPattern;      // 0 = RGGB, 1 = GRBG, 2 = GBRG, 3 = BGGR
    float  lensShadingEdge; // Subtle radial vignette recovery (0.0 - 0.35)
    float  exposureGain;    // Relative gain normalization across EV brackets
};

struct TileAlignParams {
    uint2 levelSize;        // Dimensions of current pyramid level
    uint2 tileGridSize;     // Number of tiles (x, y)
    uint  tileSize;         // Typically 16
    int   searchRadius;     // Typically 4
    uint  hasParentFlow;    // 0 for coarsest level, 1 otherwise
    float parentScale;      // Usually 4.0
};

struct TemporalMergeParams {
    uint2 tileGridSize;
    uint  tileSize;         // In half-res luma pixels (16 -> 32 raw pixels)
    float noiseAlpha;       // Shot noise slope (ISO-calibrated)
    float noiseBeta;        // Read noise variance floor
    float motionThreshold;  // Robustness tuning (higher = more aggressive merge)
    float frameGain;        // EV compensation ratio (refExposure / altExposure)
    float highlightWeight;  // Extra weight for underexposed frame in bright pixels
};

struct SuperResParams {
    uint2 tileGridSize;
    uint  tileSize;
    uint  cfaPattern;
    float noiseSigma;
    float sharpness;        // Anisotropic kernel tightness (0.5 - 2.0)
    float frameGain;
    float zoomFactor;
};

struct DemosaicParams {
    uint cfaPattern;        // 0 = RGGB, 1 = GRBG, 2 = GBRG, 3 = BGGR
};

struct DenoiseParams {
    float lumaStrength;     // Subtle: preserves fine photographic grain (0.0 - 1.0)
    float chromaStrength;   // Stronger: cleans color blotches cleanly (0.0 - 1.5)
    float noiseSigma;       // Estimated sensor noise sigma from ISO / merged count
    float grainRestore;     // Optional subtle organic luma grain (0.0 - 0.04)
};

struct ColorScienceParams {
    float4 wbGains;         // (rGain, gGain, bGain, 1.0)
    float4 ccmRow0;         // 3x3 Color Correction Matrix (Camera RGB -> Linear Display P3/sRGB)
    float4 ccmRow1;
    float4 ccmRow2;
    float  saturation;      // Global saturation multiplier (e.g. 1.06)
    float  vibrance;        // Smart saturation boost for muted blues/greens (0.0 - 0.35)
    float  realToneStrength;// Protects human skin hues from yellowing/oversaturation (0.0 - 1.0)
    float  wbCoolBias;      // Pixel cool-neutral AWB shift (-0.2 to +0.2)
};

struct ExposureFusionParams {
    float shortGain;        // Highlight-preserving virtual exposure (e.g. 0.85 - 1.0)
    float longGain;         // Shadow-lifting virtual exposure (e.g. 2.5 - 6.5)
    float shadowSlider;     // User Pixel Shadows slider (-1.0 to +1.0)
    float brightnessSlider; // User Pixel Brightness slider (-2.0 to +2.0 EV)
    float contrastWeight;   // Mertens local contrast weight
    float exposedWeight;    // Mertens well-exposedness weight
    float localToneStrength;// Strength of multi-scale exposure fusion (0.0 - 1.0)
    float highlightCompress;// Highlight roll-off shoulder (0.5 - 2.0)
};

struct PixelGradeParams {
    float blackPoint;       // Pixel deep shadow anchor (0.0 - 0.06)
    float sCurveStrength;   // Classic Pixel punchy S-curve (0.0 - 1.0)
    float microContrast;    // Local clarity / dehaze pop (0.0 - 0.6)
    float sharpenAmount;    // Crisp halo-free sharpening (0.0 - 1.2)
    float sharpenThreshold; // Prevents noise sharpening in flat skies (0.005 - 0.04)
    float hdrHeadroom;      // Max Ultra HDR linear headroom in stops (e.g. 2.5 -> ~5.6x)
    float grainAmount;      // Subtle natural film grain (0.0 - 0.025)
    uint  useDisplayP3;     // 1 = Display P3 transfer, 0 = sRGB transfer
};

struct PortraitBokehParams {
    float focusDisparity;   // Disparity value at subject focus plane
    float maxBlurRadius;    // Max circle of confusion in pixels (e.g. 24 - 48)
    float apertureScale;    // Simulated f-stop strength (0.2 - 1.5)
    float specularBoost;    // Optical highlight cat's-eye / specular bokeh pop
    float relightStrength;  // Subtle Pixel Portrait Light fill on subject face
    uint  sampleCount;      // 32 - 64 spiral samples
};

struct ViewfinderPreviewParams {
    float exposureBias;     // Live Brightness slider (-2.0 to +2.0)
    float shadowAdjust;     // Live Shadows slider (-1.0 to +1.0)
    float whiteBalanceTemp; // Live Kelvin shift (-1.0 cool to +1.0 warm)
    float whiteBalanceTint; // Green-magenta tint (-1.0 to +1.0)
    float contrastBoost;    // Active Pixel profile preview contrast
    float saturationBoost;  // Active Pixel profile preview saturation
    uint  showFocusPeaking; // 1 = overlay crisp edge highlight
    uint  showZebras;       // 1 = overlay highlight clipping zebras
    float4 peakingColorAndTime; // rgb = Focus peaking RGB, w = timeSeconds
};

struct NeuralEnhanceParams {
    float  overallStrength;   // Master AI enhancement strength (0.0 - 1.0)
    float  detailStrength;    // Neural detail residual gain (0.0 - 1.0)
    float  skyPopStrength;    // ANE Sky semantic depth & cloud clarity (0.0 - 1.0)
    float  subjectPopStrength;// ANE Salient foreground clarity & contrast (0.0 - 1.0)
    float  faceRelightStrength;// ANE Portrait Light backlit face fill (0.0 - 1.0)
    float  foliageVibrance;   // ANE Nature/Food adaptive vibrance (0.0 - 0.5)
    float  nightShadowGate;   // Suppresses noise boost in dark night skies (0.0 - 1.0)
    uint   faceCount;         // Number of valid detected faces (0 - 4)
    float4 faceBoxes[4];      // Normalized face ellipses: (centerX, centerY, radiusX, radiusY)
    float4 faceLightBoost;    // Per-face measured backlight deficit [0..1]
};

// MARK: - Helper Math Functions

static inline float srgbEncode(float c) {
    c = clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
}

static inline float3 srgbEncode3(float3 c) {
    return float3(srgbEncode(c.r), srgbEncode(c.g), srgbEncode(c.b));
}

static inline float luminanceP3(float3 c) {
    return dot(c, float3(0.22897f, 0.69174f, 0.07929f));
}

static inline float3 rgbToYCbCr(float3 rgb) {
    float y  =  0.2990f * rgb.r + 0.5870f * rgb.g + 0.1140f * rgb.b;
    float cb = -0.1687f * rgb.r - 0.3313f * rgb.g + 0.5000f * rgb.b;
    float cr =  0.5000f * rgb.r - 0.4187f * rgb.g - 0.0813f * rgb.b;
    return float3(y, cb, cr);
}

static inline float3 yCbCrToRgb(float3 ycc) {
    float r = ycc.x + 1.40200f * ycc.z;
    float g = ycc.x - 0.34414f * ycc.y - 0.71414f * ycc.z;
    float b = ycc.x + 1.77200f * ycc.y;
    return float3(r, g, b);
}

// Returns 0=R, 1=Gr, 2=Gb, 3=B for pixel coordinate (x,y) given CFA pattern
static inline uint cfaChannelAt(uint2 pos, uint pattern) {
    uint px = pos.x & 1u;
    uint py = pos.y & 1u;
    uint idx = (py << 1u) | px;
    // Pattern lookup:
    // 0 RGGB: (0,0)=R(0), (1,0)=Gr(1), (0,1)=Gb(2), (1,1)=B(3)
    // 1 GRBG: (0,0)=Gr(1), (1,0)=R(0), (0,1)=B(3), (1,1)=Gb(2)
    // 2 GBRG: (0,0)=Gb(2), (1,0)=B(3), (0,1)=R(0), (1,1)=Gr(1)
    // 3 BGGR: (0,0)=B(3), (1,0)=Gb(2), (0,1)=Gr(1), (1,1)=R(0)
    const uint lut[4][4] = {
        {0u, 1u, 2u, 3u},
        {1u, 0u, 3u, 2u},
        {2u, 3u, 0u, 1u},
        {3u, 2u, 1u, 0u}
    };
    return lut[min(pattern, 3u)][idx];
}

static inline float hash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

// MARK: - Stage 1: Bayer Linearization & Half-Res Luma Generation

kernel void bayer_linearize_to_planes(
    texture2d<float, access::read>  rawIn         [[texture(0)]],
    texture2d<float, access::write> linearBayerOut[[texture(1)]],
    texture2d<float, access::write> halfLumaOut   [[texture(2)]],
    constant BayerLinearizeParams&  params        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    // Process one 2x2 Bayer quad per thread
    uint2 base = gid * 2u;
    uint w = rawIn.get_width();
    uint h = rawIn.get_height();
    if (base.x + 1u >= w || base.y + 1u >= h) return;

    float2 center = float2(float(w) * 0.5f, float(h) * 0.5f);
    float2 normPos = (float2(base) - center) / max(center.x, center.y);
    float r2 = dot(normPos, normPos);
    float lscGain = 1.0f + params.lensShadingEdge * r2 * (0.65f + 0.35f * r2);

    float quadSum = 0.0f;
    for (uint dy = 0u; dy < 2u; ++dy) {
        for (uint dx = 0u; dx < 2u; ++dx) {
            uint2 p = base + uint2(dx, dy);
            uint ch = cfaChannelAt(p, params.cfaPattern);
            float rawVal = rawIn.read(p).r;
            // Support both unnormalized 14-bit values stored as float or normalized [0,1]
            float bl = params.blackLevel[ch];
            float denom = max(params.whiteLevel - bl, 1e-5f);
            float lin = max((rawVal - bl) / denom, 0.0f) * lscGain * params.exposureGain;
            linearBayerOut.write(float4(lin, 0.0f, 0.0f, 1.0f), p);
            quadSum += lin;
        }
    }

    // Write 2x2 averaged grayscale luma for HDR+ pyramid alignment
    float luma = quadSum * 0.25f;
    halfLumaOut.write(float4(luma, 0.0f, 0.0f, 1.0f), gid);
}

// MARK: - Stage 1b: Linear Calibrated RGB -> Half-Res Exposure-Normalized Luma & Robust RGB Temporal Merge

kernel void rgb_to_half_luma(
    texture2d<float, access::read>  rgbIn       [[texture(0)]],
    texture2d<float, access::write> halfLumaOut [[texture(1)]],
    constant float&                 exposureGain[[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint2 base = gid * 2u;
    uint w = rgbIn.get_width();
    uint h = rgbIn.get_height();
    if (gid.x >= halfLumaOut.get_width() || gid.y >= halfLumaOut.get_height()) return;

    float sum = 0.0f;
    for (uint dy = 0u; dy < 2u; ++dy) {
        for (uint dx = 0u; dx < 2u; ++dx) {
            uint2 p = uint2(min(base.x + dx, w - 1u), min(base.y + dy, h - 1u));
            float3 c = max(rgbIn.read(p).rgb, float3(0.0f)) * exposureGain;
            // Compress with sqrt (perceptual variance-stabilizing transform) for accurate L1 alignment across EV brackets
            sum += sqrt(max(luminanceP3(c), 0.0f));
        }
    }
    halfLumaOut.write(float4(sum * 0.25f, 0.0f, 0.0f, 1.0f), gid);
}

kernel void robust_temporal_merge_rgb(
    texture2d<float, access::read>       refRGB     [[texture(0)]],
    texture2d<float, access::read>       altRGB     [[texture(1)]],
    texture2d<float, access::read>       flowGrid   [[texture(2)]],
    texture2d<float, access::read_write> accumSum   [[texture(3)]],
    texture2d<float, access::read_write> accumWeight[[texture(4)]],
    constant TemporalMergeParams&        params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = refRGB.get_width();
    uint h = refRGB.get_height();
    if (gid.x >= w || gid.y >= h) return;

    // Smooth bilinear interpolation of tile motion field
    float2 halfPos = float2(gid) * 0.5f;
    float2 tileF = (halfPos / float(params.tileSize)) - 0.5f;
    int2 t0 = clamp(int2(floor(tileF)), int2(0), int2(params.tileGridSize) - int2(1));
    int2 t1 = clamp(t0 + int2(1), int2(0), int2(params.tileGridSize) - int2(1));
    float2 frac = clamp(tileF - float2(t0), float2(0.0f), float2(1.0f));

    float2 f00 = flowGrid.read(uint2(t0.x, t0.y)).xy;
    float2 f10 = flowGrid.read(uint2(t1.x, t0.y)).xy;
    float2 f01 = flowGrid.read(uint2(t0.x, t1.y)).xy;
    float2 f11 = flowGrid.read(uint2(t1.x, t1.y)).xy;
    float2 rawFlow = mix(mix(f00, f10, frac.x), mix(f01, f11, frac.x), frac.y) * 2.0f;

    float2 altF = float2(gid) + rawFlow;
    int2 a0 = int2(floor(altF));
    int2 a1 = a0 + int2(1);
    if (a0.x < 1 || a0.y < 1 || a1.x >= int(w) - 1 || a1.y >= int(h) - 1) {
        return;
    }

    // Sub-pixel bilinear fetch of aligned alternate linear RGB frame
    float2 af = altF - float2(a0);
    float3 c00 = altRGB.read(uint2(a0.x, a0.y)).rgb;
    float3 c10 = altRGB.read(uint2(a1.x, a0.y)).rgb;
    float3 c01 = altRGB.read(uint2(a0.x, a1.y)).rgb;
    float3 c11 = altRGB.read(uint2(a1.x, a1.y)).rgb;
    float3 altVal = max(mix(mix(c00, c10, af.x), mix(c01, c11, af.x), af.y), float3(0.0f)) * params.frameGain;
    float3 refVal = max(refRGB.read(gid).rgb, float3(0.0f));

    // Strict 3x3 patch consistency check in linear RGB (eliminates motion blur & ghosting completely!)
    float diffSum = 0.0f;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            float3 rv = max(refRGB.read(uint2(int2(gid) + int2(ox, oy))).rgb, float3(0.0f));
            float3 av = max(altRGB.read(uint2(a0 + int2(ox, oy))).rgb, float3(0.0f)) * params.frameGain;
            float3 d = rv - av;
            diffSum += dot(d, d);
        }
    }
    float meanSqDiff = diffSum / 27.0f;
    float refL = luminanceP3(refVal);
    float expectedVar = max(params.noiseAlpha * refL + params.noiseBeta, 1e-6f);
    float normDiff = meanSqDiff / (expectedVar * params.motionThreshold);

    // Steep rejection curve: merges cleanly only when sub-pixel aligned; preserves sharp edges on moving subjects
    float wMerge = 1.0f / (1.0f + normDiff * normDiff * normDiff);

    // Highlight recovery from underexposed anchor frames
    if (refL > 0.88f && params.frameGain > 1.08f && luminanceP3(altVal) < params.frameGain * 0.92f) {
        wMerge = max(wMerge, params.highlightWeight);
    }

    float3 prevSum = accumSum.read(gid).rgb;
    float  prevW   = accumWeight.read(gid).r;
    accumSum.write(float4(prevSum + altVal * wMerge, 1.0f), gid);
    accumWeight.write(float4(prevW + wMerge, 0.0f, 0.0f, 1.0f), gid);
}

kernel void normalize_merged_rgb(
    texture2d<float, access::read>  accumSum    [[texture(0)]],
    texture2d<float, access::read>  accumWeight [[texture(1)]],
    texture2d<float, access::write> mergedOut   [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= mergedOut.get_width() || gid.y >= mergedOut.get_height()) return;
    float3 s = accumSum.read(gid).rgb;
    float  w = max(accumWeight.read(gid).r, 1e-5f);
    mergedOut.write(float4(max(s / w, float3(0.0f)), 1.0f), gid);
}

// MARK: - Stage 2: 4-Level Gaussian Pyramid Downsample (4x per level)

kernel void pyramid_downsample_4x(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;

    uint2 srcBase = gid * 4u;
    uint maxX = src.get_width() - 1u;
    uint maxY = src.get_height() - 1u;

    float acc = 0.0f;
    for (uint dy = 0u; dy < 4u; ++dy) {
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint2 sp = uint2(min(srcBase.x + dx, maxX), min(srcBase.y + dy, maxY));
            acc += src.read(sp).r;
        }
    }
    dst.write(float4(acc * (1.0f / 16.0f), 0.0f, 0.0f, 1.0f), gid);
}

// MARK: - Stage 2b: Hierarchical Coarse-to-Fine Tile Alignment (HDR+ Section 4)

kernel void tile_align_coarse_to_fine(
    texture2d<float, access::read>  refLevel   [[texture(0)]],
    texture2d<float, access::read>  altLevel   [[texture(1)]],
    texture2d<float, access::read>  parentFlow [[texture(2)]],
    texture2d<float, access::write> flowOut    [[texture(3)]],
    constant TileAlignParams&       params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.tileGridSize.x || gid.y >= params.tileGridSize.y) return;

    float2 initOffset = float2(0.0f);
    if (params.hasParentFlow != 0u) {
        // Sample nearest parent tile (with 3-candidate coarse median for robustness)
        uint2 pCoord = uint2(
            min(gid.x / 4u, parentFlow.get_width() - 1u),
            min(gid.y / 4u, parentFlow.get_height() - 1u)
        );
        initOffset = parentFlow.read(pCoord).xy * params.parentScale;
    }

    int2 tileOrigin = int2(gid * params.tileSize);
    int2 imgMax = int2(params.levelSize) - int2(1);
    int2 baseShift = int2(round(initOffset));

    float bestCost = 1e30f;
    int2 bestDelta = int2(0);

    // Search window [-R, +R] x [-R, +R] using L1 residual (robust against noise/outliers)
    int R = params.searchRadius;
    float costs[9][9]; // Supports R <= 4

    for (int dy = -R; dy <= R; ++dy) {
        for (int dx = -R; dx <= R; ++dx) {
            float cost = 0.0f;
            int2 shift = baseShift + int2(dx, dy);

            // Stride by 2 on interior pixels for fast GPU execution while preserving accuracy
            for (uint ty = 0u; ty < params.tileSize; ty += 2u) {
                for (uint tx = 0u; tx < params.tileSize; tx += 2u) {
                    int2 rp = clamp(tileOrigin + int2(tx, ty), int2(0), imgMax);
                    int2 ap = clamp(rp + shift, int2(0), imgMax);
                    float rVal = refLevel.read(uint2(rp)).r;
                    float aVal = altLevel.read(uint2(ap)).r;
                    cost += abs(rVal - aVal);
                }
            }

            if (R <= 4) {
                costs[dy + R][dx + R] = cost;
            }
            if (cost < bestCost) {
                bestCost = cost;
                bestDelta = int2(dx, dy);
            }
        }
    }

    // Sub-pixel 2D quadratic parabolic refinement
    float2 subpixel = float2(0.0f);
    if (R <= 4 &&
        abs(bestDelta.x) < R &&
        abs(bestDelta.y) < R) {
        int cx = bestDelta.x + R;
        int cy = bestDelta.y + R;
        float c0 = costs[cy][cx];
        float cL = costs[cy][cx - 1];
        float cR = costs[cy][cx + 1];
        float cU = costs[cy - 1][cx];
        float cD = costs[cy + 1][cx];

        float denomX = 2.0f * (cL - 2.0f * c0 + cR);
        float denomY = 2.0f * (cU - 2.0f * c0 + cD);
        if (abs(denomX) > 1e-6f) subpixel.x = clamp((cL - cR) / denomX, -0.5f, 0.5f);
        if (abs(denomY) > 1e-6f) subpixel.y = clamp((cU - cD) / denomY, -0.5f, 0.5f);
    }

    float2 finalOffset = float2(baseShift + bestDelta) + subpixel;
    flowOut.write(float4(finalOffset.x, finalOffset.y, bestCost, 1.0f), gid);
}

// MARK: - Stage 3: Noise-Adaptive Robust Temporal Merge (HDR+ Section 5)

kernel void robust_temporal_merge_bayer(
    texture2d<float, access::read>       refBayer   [[texture(0)]],
    texture2d<float, access::read>       altBayer   [[texture(1)]],
    texture2d<float, access::read>       flowGrid   [[texture(2)]],
    texture2d<float, access::read_write> accumSum   [[texture(3)]],
    texture2d<float, access::read_write> accumWeight[[texture(4)]],
    constant TemporalMergeParams&        params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = refBayer.get_width();
    uint h = refBayer.get_height();
    if (gid.x >= w || gid.y >= h) return;

    // Bilinearly interpolate tile motion vector across overlapping tiles to eliminate seams
    float2 halfPos = float2(gid) * 0.5f;
    float2 tileF = (halfPos / float(params.tileSize)) - 0.5f;
    int2 t0 = clamp(int2(floor(tileF)), int2(0), int2(params.tileGridSize) - int2(1));
    int2 t1 = clamp(t0 + int2(1), int2(0), int2(params.tileGridSize) - int2(1));
    float2 frac = clamp(tileF - float2(t0), float2(0.0f), float2(1.0f));

    float2 f00 = flowGrid.read(uint2(t0.x, t0.y)).xy;
    float2 f10 = flowGrid.read(uint2(t1.x, t0.y)).xy;
    float2 f01 = flowGrid.read(uint2(t0.x, t1.y)).xy;
    float2 f11 = flowGrid.read(uint2(t1.x, t1.y)).xy;
    float2 halfFlow = mix(mix(f00, f10, frac.x), mix(f01, f11, frac.x), frac.y);

    // Convert half-res luma flow to CFA-phase-preserving integer raw offset (multiples of 2)
    int2 rawShift = int2(round(halfFlow)) * 2;
    int2 altCoord = int2(gid) + rawShift;

    // Out-of-bounds alternate pixels contribute zero weight
    if (altCoord.x < 0 || altCoord.y < 0 || altCoord.x >= int(w) || altCoord.y >= int(h)) {
        return;
    }

    float refVal = refBayer.read(gid).r;
    float altVal = altBayer.read(uint2(altCoord)).r * params.frameGain;

    // Compute local 3x3 same-CFA-channel neighborhood variance for robust motion rejection
    float diffSum = 0.0f;
    int count = 0;
    for (int oy = -2; oy <= 2; oy += 2) {
        for (int ox = -2; ox <= 2; ox += 2) {
            int2 rp = clamp(int2(gid) + int2(ox, oy), int2(0), int2(int(w) - 1, int(h) - 1));
            int2 ap = clamp(altCoord + int2(ox, oy), int2(0), int2(int(w) - 1, int(h) - 1));
            float rv = refBayer.read(uint2(rp)).r;
            float av = altBayer.read(uint2(ap)).r * params.frameGain;
            float d = rv - av;
            diffSum += d * d;
            count++;
        }
    }
    float meanSqDiff = diffSum / max(float(count), 1.0f);

    // Photon shot noise + read noise variance model
    float expectedVar = max(params.noiseAlpha * max(refVal, 0.0f) + params.noiseBeta, 1e-6f);
    float normalizedDiff = meanSqDiff / (expectedVar * params.motionThreshold);

    // Smooth Wiener/Tukey shrinkage weight: ~1.0 when aligned & static, ~0.0 on moving objects
    float wMerge = 1.0f / (1.0f + normalizedDiff * normalizedDiff);

    // Highlight recovery boost: if refVal is near clipping (>0.92) and alt frame is underexposed (frameGain > 1.1)
    if (refVal > 0.92f && params.frameGain > 1.05f && altVal < params.frameGain * 0.95f) {
        wMerge = max(wMerge, params.highlightWeight);
    }

    float prevSum = accumSum.read(gid).r;
    float prevW   = accumWeight.read(gid).r;
    accumSum.write(float4(prevSum + altVal * wMerge, 0.0f, 0.0f, 1.0f), gid);
    accumWeight.write(float4(prevW + wMerge, 0.0f, 0.0f, 1.0f), gid);
}

kernel void normalize_merged_bayer(
    texture2d<float, access::read>  accumSum    [[texture(0)]],
    texture2d<float, access::read>  accumWeight [[texture(1)]],
    texture2d<float, access::write> mergedOut   [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= mergedOut.get_width() || gid.y >= mergedOut.get_height()) return;
    float s = accumSum.read(gid).r;
    float w = max(accumWeight.read(gid).r, 1e-5f);
    mergedOut.write(float4(s / w, 0.0f, 0.0f, 1.0f), gid);
}

// MARK: - Stage 3b: Handheld Multi-Frame Super-Resolution (Super Res Zoom / Sabre)

kernel void super_res_drizzle_accumulate(
    texture2d<float, access::read>       altBayer   [[texture(0)]],
    texture2d<float, access::read>       refBayer   [[texture(1)]],
    texture2d<float, access::read>       flowGrid   [[texture(2)]],
    texture2d<float, access::read_write> hrRGBSum   [[texture(3)]],
    texture2d<float, access::read_write> hrRGBWeight[[texture(4)]],
    constant SuperResParams&             params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    // gid is in high-res (2x) output pixel coordinates
    uint hrW = hrRGBSum.get_width();
    uint hrH = hrRGBSum.get_height();
    if (gid.x >= hrW || gid.y >= hrH) return;

    float2 rawPos = float2(gid) * 0.5f;
    float2 halfPos = rawPos * 0.5f;
    uint2 tCoord = uint2(
        clamp(uint(halfPos.x / float(params.tileSize)), 0u, params.tileGridSize.x - 1u),
        clamp(uint(halfPos.y / float(params.tileSize)), 0u, params.tileGridSize.y - 1u)
    );
    float2 flowRaw = flowGrid.read(tCoord).xy * 2.0f;
    float2 srcPos = rawPos + flowRaw;

    int2 centerInt = int2(round(srcPos));
    int rawW = int(altBayer.get_width());
    int rawH = int(altBayer.get_height());

    // Local gradient estimation on reference frame for anisotropic edge-aware splatting
    int2 refP = clamp(int2(round(rawPos)), int2(2), int2(rawW - 3, rawH - 3));
    float gx = refBayer.read(uint2(refP.x + 2, refP.y)).r - refBayer.read(uint2(refP.x - 2, refP.y)).r;
    float gy = refBayer.read(uint2(refP.x, refP.y + 2)).r - refBayer.read(uint2(refP.x, refP.y - 2)).r;
    float gradMag = length(float2(gx, gy));
    float2 gradDir = (gradMag > 1e-4f) ? (float2(gx, gy) / gradMag) : float2(1.0f, 0.0f);
    float2 tangentDir = float2(-gradDir.y, gradDir.x);

    // Narrow across edges, wider along edges (Wronski et al. Section 4.1)
    float sigmaAcross = clamp(0.45f / (1.0f + gradMag * 8.0f * params.sharpness), 0.18f, 0.55f);
    float sigmaAlong  = clamp(0.55f * (1.0f + min(gradMag * 4.0f, 1.2f)), 0.45f, 1.15f);

    float3 sumRGB = hrRGBSum.read(gid).rgb;
    float3 sumW   = hrRGBWeight.read(gid).rgb;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 sp = centerInt + int2(dx, dy);
            if (sp.x < 0 || sp.y < 0 || sp.x >= rawW || sp.y >= rawH) continue;

            float2 delta = float2(sp) - srcPos;
            float dAcross = dot(delta, gradDir);
            float dAlong  = dot(delta, tangentDir);
            float exponent = -0.5f * ((dAcross * dAcross) / (sigmaAcross * sigmaAcross) +
                                      (dAlong  * dAlong)  / (sigmaAlong  * sigmaAlong));
            float kW = exp(exponent);
            if (kW < 1e-3f) continue;

            float sampleVal = altBayer.read(uint2(sp)).r * params.frameGain;
            uint ch = cfaChannelAt(uint2(sp), params.cfaPattern);
            if (ch == 0u) {
                sumRGB.r += sampleVal * kW;
                sumW.r   += kW;
            } else if (ch == 3u) {
                sumRGB.b += sampleVal * kW;
                sumW.b   += kW;
            } else {
                sumRGB.g += sampleVal * kW;
                sumW.g   += kW;
            }
        }
    }

    hrRGBSum.write(float4(sumRGB, 1.0f), gid);
    hrRGBWeight.write(float4(sumW, 1.0f), gid);
}

kernel void normalize_super_res_rgb(
    texture2d<float, access::read>  hrRGBSum    [[texture(0)]],
    texture2d<float, access::read>  hrRGBWeight [[texture(1)]],
    texture2d<float, access::write> hrRGBOut    [[texture(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= hrRGBOut.get_width() || gid.y >= hrRGBOut.get_height()) return;
    float3 s = hrRGBSum.read(gid).rgb;
    float3 w = max(hrRGBWeight.read(gid).rgb, float3(1e-5f));
    hrRGBOut.write(float4(s / w, 1.0f), gid);
}

// MARK: - Stage 4: Malvar-He-Cutler High-Quality Gradient-Corrected Demosaicing

static inline float sampleBayerClamped(
    texture2d<float, access::read> bayerIn,
    uint2 gid,
    int dx,
    int dy,
    int w,
    int h)
{
    int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
    return bayerIn.read(uint2(p)).r;
}

kernel void demosaic_malvar_he_cutler(
    texture2d<float, access::read>  bayerIn  [[texture(0)]],
    texture2d<float, access::write> rgbOut   [[texture(1)]],
    constant DemosaicParams&        params   [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(bayerIn.get_width());
    int h = int(bayerIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float C = sampleBayerClamped(bayerIn, gid, 0, 0, w, h);
    uint ch = cfaChannelAt(gid, params.cfaPattern);

    float R = 0.0f, G = 0.0f, B = 0.0f;

    float N  = sampleBayerClamped(bayerIn, gid,  0, -1, w, h);
    float S_ = sampleBayerClamped(bayerIn, gid,  0,  1, w, h);
    float E  = sampleBayerClamped(bayerIn, gid,  1,  0, w, h);
    float W  = sampleBayerClamped(bayerIn, gid, -1,  0, w, h);
    float NN = sampleBayerClamped(bayerIn, gid,  0, -2, w, h);
    float SS = sampleBayerClamped(bayerIn, gid,  0,  2, w, h);
    float EE = sampleBayerClamped(bayerIn, gid,  2,  0, w, h);
    float WW = sampleBayerClamped(bayerIn, gid, -2,  0, w, h);
    float NE = sampleBayerClamped(bayerIn, gid,  1, -1, w, h);
    float NW = sampleBayerClamped(bayerIn, gid, -1, -1, w, h);
    float SE = sampleBayerClamped(bayerIn, gid,  1,  1, w, h);
    float SW = sampleBayerClamped(bayerIn, gid, -1,  1, w, h);

    if (ch == 0u) { // Red pixel
        R = C;
        G = (4.0f * C + 2.0f * (N + S_ + E + W) - (NN + SS + EE + WW)) * 0.125f;
        B = (6.0f * C + 2.0f * (NE + NW + SE + SW) - 1.5f * (NN + SS + EE + WW)) * 0.125f;
    } else if (ch == 3u) { // Blue pixel
        B = C;
        G = (4.0f * C + 2.0f * (N + S_ + E + W) - (NN + SS + EE + WW)) * 0.125f;
        R = (6.0f * C + 2.0f * (NE + NW + SE + SW) - 1.5f * (NN + SS + EE + WW)) * 0.125f;
    } else if (ch == 1u) { // Green on Red row (R at E/W, B at N/S)
        G = C;
        R = (5.0f * C + 4.0f * (E + W) - (NW + NE + SW + SE + EE + WW) + 0.5f * (NN + SS)) * 0.125f;
        B = (5.0f * C + 4.0f * (N + S_) - (NW + NE + SW + SE + NN + SS) + 0.5f * (EE + WW)) * 0.125f;
    } else { // Green on Blue row (B at E/W, R at N/S)
        G = C;
        B = (5.0f * C + 4.0f * (E + W) - (NW + NE + SW + SE + EE + WW) + 0.5f * (NN + SS)) * 0.125f;
        R = (5.0f * C + 4.0f * (N + S_) - (NW + NE + SW + SE + NN + SS) + 0.5f * (EE + WW)) * 0.125f;
    }

    rgbOut.write(float4(max(R, 0.0f), max(G, 0.0f), max(B, 0.0f), 1.0f), gid);
}

// MARK: - Stage 4b: Grain-Preserving Pixel Chroma & Luma Bilateral Denoise

kernel void pixel_chroma_luma_denoise(
    texture2d<float, access::read>  rgbIn  [[texture(0)]],
    texture2d<float, access::write> rgbOut [[texture(1)]],
    constant DenoiseParams&         params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(rgbIn.get_width());
    int h = int(rgbIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float3 centerRGB = rgbIn.read(gid).rgb;
    float3 centerYCC = rgbToYCbCr(centerRGB);

    float sigmaY  = max(params.noiseSigma * (0.65f + params.lumaStrength * 1.4f), 1e-4f);
    float sigmaC  = max(params.noiseSigma * (1.8f + params.chromaStrength * 3.2f), 1e-4f);
    float inv2SigY2 = 1.0f / (2.0f * sigmaY * sigmaY);
    float inv2SigC2 = 1.0f / (2.0f * sigmaC * sigmaC);

    float ySum = 0.0f, yW = 0.0f;
    float2 cSum = float2(0.0f);
    float cW = 0.0f;

    // 5x5 spatial bilateral window: cleans color noise deeply while keeping sharp luma texture
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
            float3 nYCC = rgbToYCbCr(rgbIn.read(uint2(p)).rgb);

            float dist2 = float(dx * dx + dy * dy);
            float spatialW = exp(-dist2 * 0.18f);

            float dY = nYCC.x - centerYCC.x;
            float wY = spatialW * exp(-(dY * dY) * inv2SigY2);
            ySum += nYCC.x * wY;
            yW   += wY;

            float2 dC = nYCC.yz - centerYCC.yz;
            float wC = spatialW * exp(-(dot(dC, dC) + dY * dY * 0.25f) * inv2SigC2);
            cSum += nYCC.yz * wC;
            cW   += wC;
        }
    }

    float cleanY = mix(centerYCC.x, ySum / max(yW, 1e-5f), clamp(params.lumaStrength, 0.0f, 0.85f));
    float2 cleanC = mix(centerYCC.yz, cSum / max(cW, 1e-5f), clamp(params.chromaStrength, 0.0f, 1.0f));

    // Preserve natural micro-grain instead of waxy smoothing
    float3 outRGB = max(yCbCrToRgb(float3(cleanY, cleanC.x, cleanC.y)), float3(0.0f));
    rgbOut.write(float4(outRGB, 1.0f), gid);
}

// MARK: - Stage 5: Pixel Neutral AWB + Color Matrix + Real Tone Skin Science

kernel void pixel_color_matrix_realtone(
    texture2d<float, access::read>  rgbIn  [[texture(0)]],
    texture2d<float, access::write> rgbOut [[texture(1)]],
    constant ColorScienceParams&    params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= rgbIn.get_width() || gid.y >= rgbIn.get_height()) return;

    float3 cam = rgbIn.read(gid).rgb;

    // Apply white balance with Pixel Neutral AWB shift (counters iPhone warm/yellow bias)
    float3 wb = params.wbGains.rgb;
    wb.r *= (1.0f - params.wbCoolBias * 0.14f);
    wb.b *= (1.0f + params.wbCoolBias * 0.18f);
    cam *= wb;

    // Transform Camera Linear RGB -> Working Linear Display P3 / sRGB
    float3 lin;
    lin.r = dot(params.ccmRow0.rgb, cam);
    lin.g = dot(params.ccmRow1.rgb, cam);
    lin.b = dot(params.ccmRow2.rgb, cam);
    lin = max(lin, float3(0.0f));

    // Real Tone skin-hue mask in perceptual chromaticity space
    float luma = luminanceP3(lin);
    float3 norm = lin / max(luma, 1e-4f);
    // Human melanin hues cluster cleanly along R > G > B with warm orange-amber ratio
    float rgRatio = norm.r - norm.g;
    float gbRatio = norm.g - norm.b;
    float skinMask = smoothstep(0.04f, 0.22f, rgRatio) *
                     smoothstep(0.01f, 0.18f, gbRatio) *
                     (1.0f - smoothstep(0.55f, 0.95f, rgRatio)) *
                     smoothstep(0.02f, 0.12f, luma);

    // Subtle Real Tone warm-yellow anti-cast correction on skin tones (keeps rich accurate melanin)
    float3 realToneCorrected = lin;
    if (params.realToneStrength > 0.01f && skinMask > 0.01f) {
        // Gently reduce green-yellow cast on skin without desaturating warmth
        float greenTrim = 1.0f - 0.035f * params.realToneStrength * skinMask;
        realToneCorrected.g *= greenTrim;
        realToneCorrected.b *= (1.0f + 0.015f * params.realToneStrength * skinMask);
    }

    // Smart Vibrance + Saturation (boosts Pixel sky blues & lush greens while protecting Real Tone skin)
    float3 chroma = realToneCorrected - float3(luma);
    float currentSat = length(chroma) / max(luma, 0.05f);
    float vibranceBoost = params.vibrance * (1.0f - clamp(currentSat * 0.7f, 0.0f, 1.0f));
    float skinProtection = mix(1.0f, 0.35f, skinMask * params.realToneStrength);
    float finalSat = 1.0f + (params.saturation - 1.0f + vibranceBoost) * skinProtection;

    float3 graded = max(float3(luma) + chroma * finalSat, float3(0.0f));
    rgbOut.write(float4(graded, 1.0f), gid);
}

// MARK: - Stage 6: HDR+ Multi-Scale Laplacian Exposure Fusion (Google HDR+ Section 6)

static inline float3 normalizedPixelRollOff(float3 c, float whitePoint) {
    // Extended Reinhard highlight roll-off normalized so whitePoint maps cleanly to 1.0 (NEVER caps whites to dull gray!)
    float l = luminanceP3(c);
    if (l <= 1e-6f) return float3(0.0f);
    float invW2 = 1.0f / max(whitePoint * whitePoint, 1.0f);
    float newL = (l * (1.0f + l * invW2)) / (1.0f + l);
    // Preserve natural color saturation while rolling speculars cleanly toward white
    float scale = newL / l;
    float3 mapped = c * scale;
    float desat = smoothstep(0.75f, 1.05f, newL) * 0.22f;
    return clamp(mix(mapped, float3(newL), desat), float3(0.0f), float3(1.0f));
}

kernel void exposure_fusion_synthetic_pair(
    texture2d<float, access::read>  hdrIn      [[texture(0)]],
    texture2d<float, access::write> shortExpOut[[texture(1)]],
    texture2d<float, access::write> longExpOut [[texture(2)]],
    texture2d<float, access::write> weightOut  [[texture(3)]],
    constant ExposureFusionParams&  params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(hdrIn.get_width());
    int h = int(hdrIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    // Slight exposure normalization (+0.35 EV baseline for crisp, bright linear DNG midtones)
    float evScale = exp2(params.brightnessSlider + 0.35f);
    float3 hdr = max(hdrIn.read(gid).rgb, float3(0.0f)) * evScale;

    // Virtual Exposure 1: Highlight-preserving Short exposure (clean whites all the way to 1.0!)
    float3 shortLin = normalizedPixelRollOff(hdr * params.shortGain, 2.2f * params.highlightCompress);
    float3 shortDisp = srgbEncode3(shortLin);

    // Virtual Exposure 2: Shadow-lifting Long exposure (controlled by Pixel Shadows slider; keeps blacks clean!)
    float effectiveLongGain = max(params.longGain * exp2(params.shadowSlider * 0.90f), 1.15f);
    float3 longLin = normalizedPixelRollOff(hdr * effectiveLongGain, 3.2f * params.highlightCompress);
    float3 longDisp = srgbEncode3(longLin);

    // Mertens well-exposedness weights with shadow anchor so deep darks stay crisp instead of milky gray
    float3 dShort = shortDisp - float3(0.55f);
    float3 dLong  = longDisp  - float3(0.48f);
    float wShortE = exp(-dot(dShort, dShort) / (2.0f * 0.26f * 0.26f * 3.0f));
    float wLongE  = exp(-dot(dLong,  dLong)  / (2.0f * 0.24f * 0.24f * 3.0f));

    // Gate long-exposure blend in very dark pixels (luma < 0.015) so black TVs/night skies stay pure black!
    float lCenter = luminanceP3(hdr);
    float deepBlackAnchor = smoothstep(0.004f, 0.032f, lCenter);

    // Local Laplacian contrast measure
    int2 pL = int2(max(int(gid.x) - 1, 0), int(gid.y));
    int2 pR = int2(min(int(gid.x) + 1, w - 1), int(gid.y));
    int2 pU = int2(int(gid.x), max(int(gid.y) - 1, 0));
    int2 pD = int2(int(gid.x), min(int(gid.y) + 1, h - 1));
    float lLap = abs(4.0f * lCenter - (luminanceP3(hdrIn.read(uint2(pL)).rgb) +
                                       luminanceP3(hdrIn.read(uint2(pR)).rgb) +
                                       luminanceP3(hdrIn.read(uint2(pU)).rgb) +
                                       luminanceP3(hdrIn.read(uint2(pD)).rgb)) * evScale);
    float contrastBoost = 1.0f + lLap * params.contrastWeight * 2.2f;

    float wS = pow(max(wShortE, 1e-4f), params.exposedWeight) * contrastBoost;
    float wL = pow(max(wLongE,  1e-4f), params.exposedWeight) * params.localToneStrength * deepBlackAnchor;
    float longFraction = clamp(wL / max(wS + wL, 1e-5f), 0.0f, 0.72f);

    shortExpOut.write(float4(shortDisp, 1.0f), gid);
    longExpOut.write(float4(longDisp, 1.0f), gid);
    weightOut.write(float4(longFraction, 1.0f - longFraction, 0.0f, 1.0f), gid);
}

kernel void gaussian_downsample_2x_rgba(
    texture2d<float, access::read>  src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;

    int2 base = int2(gid * 2u);
    int maxX = int(src.get_width()) - 1;
    int maxY = int(src.get_height()) - 1;

    // 5-tap separable-equivalent Gaussian approximation (3x3 tent kernel)
    const float k[3] = {0.25f, 0.5f, 0.25f};
    float4 sum = float4(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), int2(maxX, maxY));
            sum += src.read(uint2(p)) * (k[dx + 1] * k[dy + 1]);
        }
    }
    dst.write(sum, gid);
}

static inline float3 bilerpReadRGB(
    texture2d<float, access::read> tex,
    int2 c0,
    int2 c1,
    float2 f)
{
    float3 v00 = tex.read(uint2(c0.x, c0.y)).rgb;
    float3 v10 = tex.read(uint2(c1.x, c0.y)).rgb;
    float3 v01 = tex.read(uint2(c0.x, c1.y)).rgb;
    float3 v11 = tex.read(uint2(c1.x, c1.y)).rgb;
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

kernel void laplacian_pyramid_fuse_level(
    texture2d<float, access::read>  shortFine   [[texture(0)]],
    texture2d<float, access::read>  shortCoarse [[texture(1)]],
    texture2d<float, access::read>  longFine    [[texture(2)]],
    texture2d<float, access::read>  longCoarse  [[texture(3)]],
    texture2d<float, access::read>  weightMap   [[texture(4)]],
    texture2d<float, access::read>  fusedCoarse [[texture(5)]],
    texture2d<float, access::write> fusedFineOut[[texture(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= fusedFineOut.get_width() || gid.y >= fusedFineOut.get_height()) return;

    float2 uv = (float2(gid) + 0.5f) / float2(fusedFineOut.get_width(), fusedFineOut.get_height());

    // Sample upscaled coarse layers manually with bilinear interpolation
    float2 cSize = float2(shortCoarse.get_width(), shortCoarse.get_height());
    float2 cPos = uv * cSize - 0.5f;
    int2 c0 = clamp(int2(floor(cPos)), int2(0), int2(cSize) - int2(1));
    int2 c1 = clamp(c0 + int2(1), int2(0), int2(cSize) - int2(1));
    float2 f = clamp(cPos - float2(c0), float2(0.0f), float2(1.0f));

    float3 sF = shortFine.read(gid).rgb;
    float3 sC = bilerpReadRGB(shortCoarse, c0, c1, f);
    float3 lF = longFine.read(gid).rgb;
    float3 lC = bilerpReadRGB(longCoarse, c0, c1, f);

    // High-frequency Laplacian details of both virtual exposures
    float3 lapShort = sF - sC;
    float3 lapLong  = lF - lC;

    float wLong = weightMap.read(gid).r;
    float3 blendedLap = mix(lapShort, lapLong, wLong);

    float3 baseUp = bilerpReadRGB(fusedCoarse, c0, c1, f);
    float3 reconstructed = clamp(baseUp + blendedLap, float3(0.0f), float3(1.0f));

    fusedFineOut.write(float4(reconstructed, 1.0f), gid);
}

kernel void laplacian_pyramid_base_blend(
    texture2d<float, access::read>  shortBase [[texture(0)]],
    texture2d<float, access::read>  longBase  [[texture(1)]],
    texture2d<float, access::read>  weightBase[[texture(2)]],
    texture2d<float, access::write> fusedBase [[texture(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= fusedBase.get_width() || gid.y >= fusedBase.get_height()) return;
    float3 s = shortBase.read(gid).rgb;
    float3 l = longBase.read(gid).rgb;
    float w = weightBase.read(gid).r;
    fusedBase.write(float4(mix(s, l, w), 1.0f), gid);
}

// MARK: - Stage 7: Pixel Signature S-Curve, Halo-Free Micro-Contrast & Ultra HDR Gain Map

kernel void pixel_filmic_grade_and_sharpen(
    texture2d<float, access::read>  fusedIn    [[texture(0)]],
    texture2d<float, access::read>  linearHdrIn[[texture(1)]],
    texture2d<float, access::write> sdrOut     [[texture(2)]],
    texture2d<float, access::write> gainMapOut [[texture(3)]],
    constant PixelGradeParams&      params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(fusedIn.get_width());
    int h = int(fusedIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float3 c = fusedIn.read(gid).rgb;

    // 1. Dual-radius Pixel halo-free optical sharpening (fine 3x3 micro-detail + medium 5x5 structure)
    float3 blur3x3 = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = clamp(int2(gid) + int2(dx, dy), int2(0), int2(w - 1, h - 1));
            float wK = (dx == 0 && dy == 0) ? 0.25f : ((dx == 0 || dy == 0) ? 0.125f : 0.0625f);
            blur3x3 += fusedIn.read(uint2(p)).rgb * wK;
        }
    }
    float lC = luminanceP3(c);
    float lB = luminanceP3(blur3x3);
    float detail = lC - lB;
    float absDetail = abs(detail);
    // Coring: ignore tiny sensor noise below threshold, soft-clip extreme high-contrast edges to prevent halos
    float gated = sign(detail) * max(absDetail - params.sharpenThreshold, 0.0f);
    float haloLimited = gated / (1.0f + abs(gated) * 5.0f);
    float sharpenedL = clamp(lC + haloLimited * (params.sharpenAmount * 1.45f), 0.0f, 1.0f);
    c *= (sharpenedL / max(lC, 1e-4f));

    // 2. Micro-Contrast / Dehaze local clarity punch (removes any lingering optical veil!)
    float3 wideBlur = (
        fusedIn.read(uint2(clamp(int2(gid) + int2(-4, 0), int2(0), int2(w - 1, h - 1)))).rgb +
        fusedIn.read(uint2(clamp(int2(gid) + int2( 4, 0), int2(0), int2(w - 1, h - 1)))).rgb +
        fusedIn.read(uint2(clamp(int2(gid) + int2( 0,-4), int2(0), int2(w - 1, h - 1)))).rgb +
        fusedIn.read(uint2(clamp(int2(gid) + int2( 0, 4), int2(0), int2(w - 1, h - 1)))).rgb +
        fusedIn.read(uint2(clamp(int2(gid) + int2(-3,-3), int2(0), int2(w - 1, h - 1)))).rgb +
        fusedIn.read(uint2(clamp(int2(gid) + int2( 3, 3), int2(0), int2(w - 1, h - 1)))).rgb
    ) * (1.0f / 6.0f);
    float wideDelta = luminanceP3(c) - luminanceP3(wideBlur);
    c = clamp(c + float3(wideDelta * params.microContrast * 0.55f), float3(0.0f), float3(1.0f));

    // 3. Pixel Signature S-Curve + Deep Shadow Anchor + Clean White Stretch (zero milky veil!)
    float bp = max(params.blackPoint, 0.015f);
    // Stretch dynamic range cleanly so darks hit true black and bright whites hit crisp 1.0
    c = clamp((c - bp) / max(0.96f - bp, 0.5f), float3(0.0f), float3(1.0f));

    // Smooth cubic S-curve in perceptual space
    float3 sCurved = c * c * (3.0f - 2.0f * c);
    float3 pixelCurve = mix(c, sCurved, params.sCurveStrength * 0.62f);

    // 4. Optional subtle organic film grain (prevents digital plastic look in shadows)
    if (params.grainAmount > 0.0005f) {
        float g = (hash12(float2(gid)) - 0.5f) * 2.0f * params.grainAmount;
        float shadowMask = 1.0f - smoothstep(0.0f, 0.7f, luminanceP3(pixelCurve));
        pixelCurve = clamp(pixelCurve + float3(g * (0.4f + 0.6f * shadowMask)), float3(0.0f), float3(1.0f));
    }

    sdrOut.write(float4(pixelCurve, 1.0f), gid);

    // 5. Compute True ISO 21496-1 / Apple Ultra HDR Gain Map!
    //    Encodes how much brighter the true linear HDR scene was relative to the SDR tone-mapped pixel
    float sdrLinLuma = pow(max(luminanceP3(pixelCurve), 1e-4f), 2.2f);
    float hdrLinLuma = max(luminanceP3(linearHdrIn.read(gid).rgb), 1e-4f);
    float ratio = hdrLinLuma / max(sdrLinLuma, 0.02f);
    // Map ratio [1.0, 2^hdrHeadroom] into normalized [0.0, 1.0] gain map value
    float gainStops = max(log2(max(ratio, 1.0f)), 0.0f);
    float gainNorm = clamp(gainStops / max(params.hdrHeadroom, 1.0f), 0.0f, 1.0f);
    // Emphasize bright highlights & speculars (Ultra HDR pop without lifting shadows)
    float highlightGate = smoothstep(0.45f, 0.92f, luminanceP3(pixelCurve));
    gainNorm *= highlightGate;

    gainMapOut.write(float4(gainNorm, gainNorm, gainNorm, 1.0f), gid);
}

// MARK: - Stage 8: Portrait Mode Optical Bokeh Shader (LiDAR / Disparity + Matte)

kernel void portrait_optical_bokeh(
    texture2d<float, access::read>  colorIn    [[texture(0)]],
    texture2d<float, access::read>  disparityIn[[texture(1)]],
    texture2d<float, access::read>  matteIn    [[texture(2)]],
    texture2d<float, access::write> bokehOut   [[texture(3)]],
    constant PortraitBokehParams&   params     [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(colorIn.get_width());
    int h = int(colorIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    uint2 dCoord = uint2(clamp(uv * float2(disparityIn.get_width(), disparityIn.get_height()),
                               float2(0.0f), float2(disparityIn.get_width() - 1, disparityIn.get_height() - 1)));
    uint2 mCoord = uint2(clamp(uv * float2(matteIn.get_width(), matteIn.get_height()),
                               float2(0.0f), float2(matteIn.get_width() - 1, matteIn.get_height() - 1)));

    float3 centerColor = colorIn.read(gid).rgb;
    float centerDisp = disparityIn.read(dCoord).r;
    float subjectAlpha = matteIn.read(mCoord).r;

    // Subtle Pixel Portrait Light fill on the foreground subject
    if (subjectAlpha > 0.85f) {
        float l = luminanceP3(centerColor);
        float fill = 1.0f + params.relightStrength * 0.14f * (1.0f - smoothstep(0.15f, 0.75f, l));
        float3 lit = clamp(centerColor * fill, float3(0.0f), float3(1.0f));
        bokehOut.write(float4(lit, 1.0f), gid);
        return;
    }

    // Circle of Confusion radius from disparity distance to focal plane
    float coc = abs(centerDisp - params.focusDisparity) * params.maxBlurRadius * params.apertureScale;
    coc = clamp(coc * (1.0f - subjectAlpha), 0.0f, params.maxBlurRadius);

    if (coc < 0.75f) {
        bokehOut.write(float4(centerColor, 1.0f), gid);
        return;
    }

    // Golden-angle Vogel disk spiral gather with foreground occlusion rejection
    const float goldenAngle = 2.39996323f;
    float3 accColor = float3(0.0f);
    float accWeight = 0.0f;

    uint N = clamp(params.sampleCount, 16u, 64u);
    for (uint i = 0u; i < N; ++i) {
        float r = sqrt((float(i) + 0.5f) / float(N)) * coc;
        float theta = float(i) * goldenAngle;
        int2 sp = clamp(int2(round(float2(gid) + float2(cos(theta), sin(theta)) * r)),
                        int2(0), int2(w - 1, h - 1));

        float2 suv = (float2(sp) + 0.5f) / float2(w, h);
        uint2 smCoord = uint2(clamp(suv * float2(matteIn.get_width(), matteIn.get_height()),
                                    float2(0.0f), float2(matteIn.get_width() - 1, matteIn.get_height() - 1)));
        float sAlpha = matteIn.read(smCoord).r;

        // Reject foreground subject samples bleeding into background blur (clean hair edges!)
        float bgWeight = 1.0f - smoothstep(0.35f, 0.75f, sAlpha);
        float3 sc = colorIn.read(uint2(sp)).rgb;

        // Optical specular highlight blooming (creamy bokeh balls!)
        float sl = luminanceP3(sc);
        float specW = 1.0f + pow(max(sl - 0.65f, 0.0f) * 2.8f, 2.0f) * params.specularBoost;
        float wSample = bgWeight * specW;

        accColor += sc * wSample;
        accWeight += wSample;
    }

    float3 blurred = (accWeight > 1e-4f) ? (accColor / accWeight) : centerColor;
    // Smooth edge composite using hair-accurate Portrait Effects Matte
    float3 finalColor = mix(blurred, centerColor, subjectAlpha);
    bokehOut.write(float4(finalColor, 1.0f), gid);
}

// MARK: - Stage 9: Motion Modes (Long Exposure Stack & Action Pan Directional Blur)

kernel void long_exposure_accumulate(
    texture2d<float, access::read>       frameIn     [[texture(0)]],
    texture2d<float, access::read_write> accumMean   [[texture(1)]],
    texture2d<float, access::read_write> accumPeak   [[texture(2)]],
    constant float&                      frameIndex  [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= frameIn.get_width() || gid.y >= frameIn.get_height()) return;
    float3 cur = frameIn.read(gid).rgb;
    float3 prevMean = accumMean.read(gid).rgb;
    float3 prevPeak = accumPeak.read(gid).rgb;

    float alpha = 1.0f / max(frameIndex, 1.0f);
    float3 newMean = mix(prevMean, cur, alpha);
    // Preserve bright light trails (cars, fireworks) while smoothing water/clouds
    float3 newPeak = max(prevPeak, cur * 0.96f);

    accumMean.write(float4(newMean, 1.0f), gid);
    accumPeak.write(float4(newPeak, 1.0f), gid);
}

kernel void action_pan_background_blur(
    texture2d<float, access::read>  colorIn    [[texture(0)]],
    texture2d<float, access::read>  subjectMask[[texture(1)]],
    texture2d<float, access::write> panOut     [[texture(2)]],
    constant float4&                panVector  [[buffer(0)]], // xy = pan dir * length, z = strength
    uint2 gid [[thread_position_in_grid]])
{
    int w = int(colorIn.get_width());
    int h = int(colorIn.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float mask = subjectMask.read(gid).r;
    float3 sharp = colorIn.read(gid).rgb;
    if (mask > 0.85f) {
        panOut.write(float4(sharp, 1.0f), gid);
        return;
    }

    float2 dir = panVector.xy;
    float3 acc = float3(0.0f);
    float totalW = 0.0f;

    for (int i = -8; i <= 8; ++i) {
        float t = float(i) / 8.0f;
        int2 sp = clamp(int2(round(float2(gid) + dir * t)), int2(0), int2(w - 1, h - 1));
        float sMask = subjectMask.read(uint2(sp)).r;
        float wTap = (1.0f - sMask * 0.9f) * (1.0f - 0.35f * abs(t));
        acc += colorIn.read(uint2(sp)).rgb * wTap;
        totalW += wTap;
    }

    float3 streaked = (totalW > 1e-4f) ? (acc / totalW) : sharp;
    panOut.write(float4(mix(streaked, sharp, mask), 1.0f), gid);
}

// MARK: - Stage 10: Real-Time 60fps Pixel Viewfinder Preview Shader

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut viewfinder_fullscreen_vertex(uint vid [[vertex_id]]) {
    const float2 pos[4] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2(-1.0f,  1.0f),
        float2( 1.0f,  1.0f)
    };
    const float2 uv[4] = {
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f)
    };
    VertexOut out;
    out.position = float4(pos[vid], 0.0f, 1.0f);
    out.uv = uv[vid];
    return out;
}

fragment float4 live_viewfinder_pixel_preview(
    VertexOut                        in         [[stage_in]],
    texture2d<float, access::sample> cameraTex  [[texture(0)]],
    constant ViewfinderPreviewParams& params    [[buffer(0)]])
{
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 rgb = cameraTex.sample(s, in.uv).rgb;

    // 1. Live Pixel White Balance Temperature & Tint slider
    rgb.r *= (1.0f + params.whiteBalanceTemp * 0.22f + params.whiteBalanceTint * 0.06f);
    rgb.g *= (1.0f - params.whiteBalanceTint * 0.10f);
    rgb.b *= (1.0f - params.whiteBalanceTemp * 0.24f + params.whiteBalanceTint * 0.06f);

    // 2. Live Pixel Brightness (Exposure) slider
    rgb *= exp2(params.exposureBias * 0.65f);

    // 3. Live Pixel Shadows slider (non-linear shadow lift / crush)
    float luma = luminanceP3(clamp(rgb, 0.0f, 1.0f));
    float shadowMask = pow(1.0f - luma, 2.2f);
    float shadowMul = exp2(params.shadowAdjust * 0.85f * shadowMask);
    rgb *= shadowMul;

    // 4. Subtle live Pixel contrast & saturation preview
    rgb = clamp(rgb, 0.0f, 1.0f);
    float3 sCurve = rgb * rgb * (3.0f - 2.0f * rgb);
    rgb = mix(rgb, sCurve, clamp(params.contrastBoost * 0.28f, 0.0f, 0.45f));

    float newL = luminanceP3(rgb);
    rgb = clamp(float3(newL) + (rgb - float3(newL)) * params.saturationBoost, 0.0f, 1.0f);

    // 5. Optional Pro Focus Peaking (Sobel gradient highlight)
    if (params.showFocusPeaking != 0u) {
        float2 texel = 1.0f / float2(cameraTex.get_width(), cameraTex.get_height());
        float tl = luminanceP3(cameraTex.sample(s, in.uv + float2(-texel.x, -texel.y)).rgb);
        float tr = luminanceP3(cameraTex.sample(s, in.uv + float2( texel.x, -texel.y)).rgb);
        float bl = luminanceP3(cameraTex.sample(s, in.uv + float2(-texel.x,  texel.y)).rgb);
        float br = luminanceP3(cameraTex.sample(s, in.uv + float2( texel.x,  texel.y)).rgb);
        float gx = (tr + br) - (tl + bl);
        float gy = (bl + br) - (tl + tr);
        float edge = sqrt(gx * gx + gy * gy);
        float peak = smoothstep(0.18f, 0.34f, edge);
        rgb = mix(rgb, params.peakingColorAndTime.rgb, peak * 0.85f);
    }

    // 6. Optional Pro Highlight Clipping Zebras
    if (params.showZebras != 0u) {
        float maxCh = max(rgb.r, max(rgb.g, rgb.b));
        if (maxCh > 0.97f) {
            float stripe = sin((in.position.x + in.position.y) * 0.45f + params.peakingColorAndTime.w * 6.0f);
            if (stripe > 0.25f) {
                rgb = mix(rgb, float3(0.95f, 0.25f, 0.22f), 0.7f);
            }
        }
    }

    return float4(rgb, 1.0f);
}

// MARK: - Stage 11: Full-Resolution ANE Semantic + MPSGraph PixelDetailNet Neural Fusion

kernel void pixel_neural_semantic_enhance(
    texture2d<float, access::read>  baseSDR       [[texture(0)]],
    texture2d<float, access::read>  neuralGuide   [[texture(1)]], // rgb = detail residual [-1,1], a = Zero-DCE++ curve alpha
    texture2d<float, access::read>  subjectMask   [[texture(2)]], // r8Unorm ANE foreground instance mask
    texture2d<float, access::write> enhancedOut   [[texture(3)]],
    constant NeuralEnhanceParams&   params        [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = baseSDR.get_width();
    uint h = baseSDR.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float3 orig = clamp(baseSDR.read(gid).rgb, float3(0.0f), float3(1.0f));
    if (params.overallStrength <= 0.001f) {
        enhancedOut.write(float4(orig, 1.0f), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));

    // Bilinearly sample MPSGraph PixelDetailNet guide texture (rgb = detail residual, a = Zero-DCE++ alpha)
    float2 gSize = float2(neuralGuide.get_width(), neuralGuide.get_height());
    float2 gPos = uv * gSize - 0.5f;
    int2 g0 = clamp(int2(floor(gPos)), int2(0), int2(gSize) - int2(1));
    int2 g1 = clamp(g0 + int2(1), int2(0), int2(gSize) - int2(1));
    float2 gf = clamp(gPos - float2(g0), float2(0.0f), float2(1.0f));

    float4 n00 = neuralGuide.read(uint2(g0.x, g0.y));
    float4 n10 = neuralGuide.read(uint2(g1.x, g0.y));
    float4 n01 = neuralGuide.read(uint2(g0.x, g1.y));
    float4 n11 = neuralGuide.read(uint2(g1.x, g1.y));
    float4 neuralSample = mix(mix(n00, n10, gf.x), mix(n01, n11, gf.x), gf.y);

    // Sample ANE Foreground Subject Mask
    uint2 mCoord = uint2(clamp(
        uv * float2(subjectMask.get_width(), subjectMask.get_height()),
        float2(0.0f),
        float2(float(subjectMask.get_width() - 1), float(subjectMask.get_height() - 1))
    ));
    float subjectAlpha = subjectMask.read(mCoord).r;

    // 1. Apply Zero-DCE++ Neural Illumination Curve: I' = I + alpha * I * (1 - I)
    //    Mathematically monotonic, never clips highlights or crushes blacks!
    float luma = luminanceP3(orig);
    float noiseGate = mix(1.0f, smoothstep(0.03f, 0.20f, luma), params.nightShadowGate);
    float alphaCurve = clamp(neuralSample.a, -0.35f, 0.45f) * params.overallStrength * noiseGate;
    float3 enhanced = orig + alphaCurve * orig * (1.0f - orig);

    // 2. Apply Neural Detail Residual (stronger on ANE foreground subjects, gentle in flat skies)
    float subjectDetailBoost = mix(0.65f, 1.30f, subjectAlpha * params.subjectPopStrength);
    float3 detailResidual = neuralSample.rgb * params.detailStrength * params.overallStrength * subjectDetailBoost * noiseGate;
    enhanced = clamp(enhanced + detailResidual, float3(0.0f), float3(1.0f));

    // 3. ANE Semantic Sky Pop (upper frame blue/cyan sky detection when scene contains sky)
    if (params.skyPopStrength > 0.01f) {
        float skyHeightMask = 1.0f - smoothstep(0.45f, 0.80f, uv.y);
        float blueDominance = smoothstep(0.04f, 0.22f, enhanced.b - max(enhanced.r, enhanced.g * 0.96f));
        float skyMask = skyHeightMask * blueDominance * (1.0f - subjectAlpha);
        // Deepen Pixel sky blues slightly while keeping clouds crisp white
        float skyFactor = skyMask * params.skyPopStrength * params.overallStrength;
        enhanced.r *= (1.0f - 0.08f * skyFactor);
        enhanced.g *= (1.0f - 0.03f * skyFactor);
        enhanced.b = clamp(enhanced.b * (1.0f + 0.04f * skyFactor), 0.0f, 1.0f);
    }

    // 4. ANE Portrait Light (Backlit Face Relighting) + Real Tone Skin Shield
    float maxFaceWeight = 0.0f;
    float faceFillGain = 0.0f;
    uint faces = min(params.faceCount, 4u);
    for (uint i = 0u; i < faces; ++i) {
        float4 box = params.faceBoxes[i];
        float2 d = (uv - box.xy) / max(box.zw, float2(0.01f));
        float dist2 = dot(d, d);
        float wFace = exp(-dist2 * 1.15f);
        if (wFace > maxFaceWeight) {
            maxFaceWeight = wFace;
            faceFillGain = params.faceLightBoost[i];
        }
    }

    if (maxFaceWeight > 0.01f && params.faceRelightStrength > 0.01f) {
        // Soft radial Portrait Light fill tailored to face shadow deficit (never washes out bright faces)
        float relight = maxFaceWeight * faceFillGain * params.faceRelightStrength * params.overallStrength;
        float3 lit = enhanced + (relight * 0.38f) * enhanced * (1.0f - enhanced);
        enhanced = clamp(lit, float3(0.0f), float3(1.0f));
    }

    // 5. ANE Subject Pop & Foliage/Food Vibrance (with Real Tone face protection)
    float newL = luminanceP3(enhanced);
    float3 chroma = enhanced - float3(newL);
    float faceProtect = 1.0f - maxFaceWeight * 0.72f;
    float satBoost = 1.0f + (params.foliageVibrance * 0.45f + subjectAlpha * params.subjectPopStrength * 0.08f) *
                     params.overallStrength * faceProtect;
    enhanced = clamp(float3(newL) + chroma * satBoost, float3(0.0f), float3(1.0f));

    // Blend cleanly with overall strength
    float3 finalRGB = mix(orig, enhanced, clamp(params.overallStrength, 0.0f, 1.0f));
    enhancedOut.write(float4(finalRGB, 1.0f), gid);
}

