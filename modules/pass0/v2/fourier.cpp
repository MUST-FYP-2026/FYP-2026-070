// Fourier-Mellin rotation/scale followed by raw and phase correlation translation.
// Input: two same-size CV_32FC1 mip4 frames in [0, 1]. Output: prev -> curr 2x3.
// Standalone implementation; compile this source directly with OpenCV.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "fourier_initial_motion_ncc_stream.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hcpu::fourier {
using SteadyClock = std::chrono::steady_clock;
using StageSink = std::function<void(const std::string&, SteadyClock::time_point)>;

constexpr int kPolarAngles = 180;
constexpr int kPolarRadii = 96;
constexpr int kPhaseTop = 4;

struct PhasePeak {
    double dx = 0.0;
    double dy = 0.0;
    double quality = 0.0;
};


struct LinearSeed {
    double angle = 0.0;
    double scale = 1.0;
    std::string origin;
};

// Fixed current-frame data shared by translation searches for every seed.
struct PhaseReference {
    cv::Mat window;
    cv::Mat spectrum;
    bool flat = false;
};

static double hann1(int i, int n) {
    if (n <= 1) return 1.0;
    return 0.5 - 0.5 * std::cos(2.0 * CV_PI * i / (n - 1));
}

static cv::Mat hann2(cv::Size size) {
    cv::Mat w(size, CV_32F);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            w.at<float>(y, x) = static_cast<float>(hann1(y, size.height) * hann1(x, size.width));
    return w;
}


static cv::Matx23d makeLinear(double angleDeg, double scale, int w, int h) {
    cv::Mat m = cv::getRotationMatrix2D(cv::Point2f((w - 1) * 0.5f, (h - 1) * 0.5f),
                                        angleDeg, scale);
    cv::Mat d;
    m.convertTo(d, CV_64F);
    cv::Matx23d g;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c)
            g(r,c) = d.at<double>(r,c);
    return g;
}


static cv::Mat roiCopy(const cv::Mat& a, const cv::Rect& r) {
    return a(r).clone();
}

static double meanValue(const cv::Mat& a) {
    return cv::mean(a)[0];
}

static double stdValue(const cv::Mat& a) {
    cv::Scalar mean, sd;
    cv::meanStdDev(a, mean, sd);
    return sd[0];
}


static PhaseReference preparePhaseReference(const cv::Mat& image,
                                           const cv::Mat* fixedWindow = nullptr) {
    CV_Assert(image.type() == CV_32FC1);
    PhaseReference out;
    out.flat = stdValue(image) < 1e-7;
    if (out.flat) return out;
    if (fixedWindow) {
        CV_Assert(fixedWindow->size()==image.size() && fixedWindow->type()==CV_32FC1);
        out.window = *fixedWindow;
    } else out.window = hann2(image.size());
    cv::Mat centered = (image - meanValue(image)).mul(out.window);
    cv::dft(centered, out.spectrum, cv::DFT_COMPLEX_OUTPUT);
    return out;
}

// Phase correlation with the same four-peak suppression and parabolic
// subpixel refinement used by g_motion.phase_candidates.
// COMPLEXITY DETAIL B/D: shared by polar phase search and translation search.
// With a cached current-frame reference, one call performs one forward DFT
// and one inverse DFT; otherwise it performs two forward and one inverse.
static std::vector<PhasePeak> phaseCandidates(const cv::Mat& aIn,
                                               const cv::Mat& bIn,
                                               int top = kPhaseTop,
                                               bool useWindow = true,
                                               const PhaseReference* cachedB = nullptr,
                                               const cv::Mat* cachedAFft = nullptr,
                                               const cv::Mat* cachedBFft = nullptr,
                                               const bool* knownFlatA = nullptr,
                                               const bool* knownFlatB = nullptr) {
    CV_Assert(aIn.type() == CV_32FC1 && bIn.type() == CV_32FC1 && aIn.size() == bIn.size());
    if ((knownFlatA ? *knownFlatA : stdValue(aIn) < 1e-7) ||
        (cachedB ? cachedB->flat : (knownFlatB ? *knownFlatB : stdValue(bIn) < 1e-7))) return {};
    const int h = aIn.rows, w = aIn.cols;
    cv::Mat f0, f1;
    if (cachedAFft && cachedBFft) {
        CV_Assert(!useWindow && !cachedB && cachedAFft->size()==aIn.size() &&
                  cachedBFft->size()==bIn.size());
        f0=*cachedAFft; f1=*cachedBFft;
    } else {
        cv::Mat a = aIn - meanValue(aIn), b;
        if (cachedB) {
            CV_Assert(useWindow && cachedB->window.size() == aIn.size() &&
                      !cachedB->spectrum.empty());
            a = a.mul(cachedB->window);
        } else {
            b = bIn - meanValue(bIn);
        }
        if (useWindow && !cachedB) {
            cv::Mat win = hann2(a.size());
            a = a.mul(win);
            b = b.mul(win);
        }
        cv::dft(a, f0, cv::DFT_COMPLEX_OUTPUT);
        if (cachedB) f1 = cachedB->spectrum;
        else cv::dft(b, f1, cv::DFT_COMPLEX_OUTPUT);
    }
    cv::Mat cross;
    cv::mulSpectrums(f1, f0, cross, 0, true);  // F1 * conjugate(F0)
    for (int y = 0; y < h; ++y) {
        cv::Vec2f* row = cross.ptr<cv::Vec2f>(y);
        for (int x = 0; x < w; ++x) {
            const float mag = std::max(std::hypot(row[x][0], row[x][1]), 1e-12f);
            row[x][0] /= mag;
            row[x][1] /= mag;
        }
    }
    cv::Mat corr;
    cv::dft(cross, corr, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    cv::Mat work = corr.clone();
    std::vector<PhasePeak> peaks;
    auto parabola = [](float l, float c, float r) {
        const double den = static_cast<double>(l) - 2.0 * c + r;
        if (std::abs(den) <= 1e-12) return 0.0;
        return std::clamp(0.5 * (static_cast<double>(l) - r) / den, -0.5, 0.5);
    };
    auto wrap = [](int p, int n) { p %= n; return p < 0 ? p + n : p; };

    for (int k = 0; k < top; ++k) {
        double best = -std::numeric_limits<double>::infinity();
        int bx = -1, by = -1;
        for (int y = 0; y < h; ++y) {
            const float* row = work.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                if (row[x] > best) { best = row[x]; bx = x; by = y; }
            }
        }
        if (bx < 0 || !std::isfinite(best)) break;
        const double dxSub = parabola(corr.at<float>(by, wrap(bx-1,w)),
                                      corr.at<float>(by,bx),
                                      corr.at<float>(by,wrap(bx+1,w)));
        const double dySub = parabola(corr.at<float>(wrap(by-1,h),bx),
                                      corr.at<float>(by,bx),
                                      corr.at<float>(wrap(by+1,h),bx));
        double dx = bx + dxSub, dy = by + dySub;
        if (dx > w * 0.5) dx -= w;
        if (dy > h * 0.5) dy -= h;
        peaks.push_back({dx, dy, corr.at<float>(by,bx)});
        for (int oy = -3; oy <= 3; ++oy)
            for (int ox = -3; ox <= 3; ++ox)
                work.at<float>(wrap(by+oy,h), wrap(bx+ox,w)) = -std::numeric_limits<float>::infinity();
    }
    return peaks;
}

struct FourierGeometry {
    cv::Size roiSize;
    int side = 0;
    double radialStep = 0.0;
    cv::Mat hann, mapX, mapY;
    std::array<float,kPolarRadii> polarWindow{};
};

static FourierGeometry makeFourierGeometry(cv::Size size) {
    FourierGeometry g;
    g.roiSize=size;
    g.side=cv::getOptimalDFTSize(std::max(size.width,size.height));
    g.hann=hann2(size);
    const double logSpan=std::log((g.side*.5-2.0)/2.0);
    g.radialStep=logSpan/(kPolarRadii-1);
    g.mapX.create(kPolarAngles,kPolarRadii,CV_32F);
    g.mapY.create(kPolarAngles,kPolarRadii,CV_32F);
    for(int a=0;a<kPolarAngles;++a) {
        const double angle=a*CV_PI/kPolarAngles;
        for(int r=0;r<kPolarRadii;++r) {
            const double rho=2.0*std::exp(r*g.radialStep);
            g.mapX.at<float>(a,r)=static_cast<float>(g.side/2+std::cos(angle)*rho);
            g.mapY.at<float>(a,r)=static_cast<float>(g.side/2+std::sin(angle)*rho);
        }
    }
    for(int r=0;r<kPolarRadii;++r)
        g.polarWindow[r]=static_cast<float>(hann1(r,kPolarRadii));
    return g;
}

// One ROI image -> one square DFT -> one 96x180 polar image.
// The square DFT cannot be cropped into the ROI-sized translation DFT:
// zero-padding changes the sampled frequency grid. Reconstructing the ROI
// signal and transforming it again would lose the intended FFT saving.
static cv::Mat logPolarSpectrum(const cv::Mat& image,const FourierGeometry& g) {
    const int h = image.rows, w = image.cols;
    CV_Assert(image.size()==g.roiSize);
    const int side=g.side;
    cv::Mat values = (image - meanValue(image)).mul(g.hann);
    cv::Mat padded = cv::Mat::zeros(side, side, CV_32F);
    const int y0 = (side - h) / 2, x0 = (side - w) / 2;
    values.copyTo(padded(cv::Rect(x0, y0, w, h)));

    cv::Mat f, planes[2], mag;
    cv::dft(padded, f, cv::DFT_COMPLEX_OUTPUT);
    cv::split(f, planes);
    cv::magnitude(planes[0], planes[1], mag);
    mag += 1.0f;
    cv::log(mag, mag);
    cv::Mat shifted(side, side, CV_32F);
    // fftshift: ceil(side/2) works for odd sizes; even sizes keep the same shift.
    const int frequencyShift = (side + 1) / 2;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            shifted.at<float>(y,x) = mag.at<float>((y + frequencyShift) % side,
                                                  (x + frequencyShift) % side);

    cv::Mat polar;
    cv::remap(shifted, polar, g.mapX, g.mapY, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    cv::Mat colMean;
    cv::reduce(polar, colMean, 0, cv::REDUCE_AVG, CV_32F);
    for (int y = 0; y < polar.rows; ++y)
        for (int x = 0; x < polar.cols; ++x)
            polar.at<float>(y,x) = (polar.at<float>(y,x) - colMean.at<float>(0,x)) *
                                   g.polarWindow[x];
    return polar;
}

// Caller owns this cache. Frame IDs must refer to immutable pixel data.
// Keeping two entries lets A->B reuse B in B->C without copying the image.
struct FourierFrame {
    uint64_t id = 0;
    bool ready = false;
    bool polarFlat = false;
    cv::Mat polar, polarFft;
};

class FourierCache {
public:
    int geometryBuilds = 0, frameBuilds = 0, frameHits = 0;

    const FourierGeometry& geometry(cv::Size roiSize) {
        if (geometry_.side==0 || geometry_.roiSize!=roiSize) {
            geometry_=makeFourierGeometry(roiSize);
            frames_={}; nextSlot_=0; ++geometryBuilds;
        }
        return geometry_;
    }

    const FourierFrame& frame(uint64_t id,const cv::Mat& image,cv::Rect roi) {
        const FourierGeometry& g=geometry(roi.size());
        for(const auto& f:frames_)
            if(f.ready && f.id==id) { ++frameHits; return f; }
        FourierFrame& f=frames_[nextSlot_];
        nextSlot_=(nextSlot_+1)%frames_.size();
        f.id=id;
        f.polar=logPolarSpectrum(roiCopy(image,roi),g);
        f.polarFlat=stdValue(f.polar)<1e-7;
        cv::dft(f.polar-meanValue(f.polar),f.polarFft,cv::DFT_COMPLEX_OUTPUT);
        f.ready=true; ++frameBuilds;
        return f;
    }
private:
    FourierGeometry geometry_;
    std::array<FourierFrame,2> frames_{};
    size_t nextSlot_=0;
};


static std::vector<cv::Rect> searchRois(int w, int h) {
    return {cv::Rect(static_cast<int>(.12*w), static_cast<int>(.12*h),
                                    static_cast<int>(.88*w)-static_cast<int>(.12*w),
                                    static_cast<int>(.78*h)-static_cast<int>(.12*h))};
}

struct TranslationPeak {
    double dx = 0.0;
    double dy = 0.0;
    double strength = 0.0;
};

// One ROI image -> one zero-padded spectrum. The source and target use exactly
// the same padding; no Hann window or mean subtraction is applied here.
static cv::Mat translationSpectrum(const cv::Mat& roiImage, cv::Size fftSize) {
    CV_Assert(roiImage.type() == CV_32FC1 &&
              roiImage.cols <= fftSize.width && roiImage.rows <= fftSize.height);
    cv::Mat padded = cv::Mat::zeros(fftSize, CV_32F), spectrum;
    roiImage.copyTo(padded(cv::Rect(0, 0, roiImage.cols, roiImage.rows)));
    cv::dft(padded, spectrum, cv::DFT_COMPLEX_OUTPUT);
    return spectrum;
}

// Keep three distinct peaks on the physical linear-shift grid. Both raw and
// phase correlation use this same peak extraction and parabolic refinement.
static std::vector<TranslationPeak> correlationPeaks(const cv::Mat& corr,
                                                      cv::Size roiSize, int top = 3) {
    CV_Assert(corr.type() == CV_32FC1);
    const int sh = corr.rows, sw = corr.cols;
    cv::Mat eligible = corr.clone();
    for (int y = 0; y < sh; ++y) for (int x = 0; x < sw; ++x) {
        const int dx = x > roiSize.width - 1 ? x - sw : x;
        const int dy = y > roiSize.height - 1 ? y - sh : y;
        if (std::abs(dx) >= roiSize.width || std::abs(dy) >= roiSize.height)
            eligible.at<float>(y, x) = -std::numeric_limits<float>::infinity();
    }
    cv::Mat work = eligible.clone();
    std::vector<TranslationPeak> peaks;
    auto wrap = [](int p, int size) { p %= size; return p < 0 ? p + size : p; };
    auto refine = [](float left, float center, float right) {
        if (!std::isfinite(left) || !std::isfinite(center) || !std::isfinite(right)) return 0.0;
        const double den = double(left) - 2.0 * center + right;
        return std::abs(den) > 1e-9 ?
            std::clamp(0.5 * (double(left) - right) / den, -0.5, 0.5) : 0.0;
    };
    for (int i = 0; i < top; ++i) {
        double best;
        cv::Point p;
        cv::minMaxLoc(work, nullptr, &best, nullptr, &p);
        if (!std::isfinite(best)) break;
        const double subX = refine(eligible.at<float>(p.y, wrap(p.x - 1, sw)),
                                   eligible.at<float>(p.y, p.x),
                                   eligible.at<float>(p.y, wrap(p.x + 1, sw)));
        const double subY = refine(eligible.at<float>(wrap(p.y - 1, sh), p.x),
                                   eligible.at<float>(p.y, p.x),
                                   eligible.at<float>(wrap(p.y + 1, sh), p.x));
        const int dx = p.x > roiSize.width - 1 ? p.x - sw : p.x;
        const int dy = p.y > roiSize.height - 1 ? p.y - sh : p.y;
        peaks.push_back({dx + subX, dy + subY, best});
        for (int oy = -4; oy <= 4; ++oy) for (int ox = -4; ox <= 4; ++ox)
            work.at<float>(wrap(p.y + oy, sh), wrap(p.x + ox, sw)) =
                -std::numeric_limits<float>::infinity();
    }
    return peaks;
}

// The target FFT is fixed for all rotation/scale seeds in a frame pair.
// Invalid warped-source pixels are zeroed before both correlation methods.
static std::vector<TranslationPeak> translationPeaks(const cv::Mat& warpedRoi,
                                                      const cv::Mat& validRoi,
                                                      const cv::Mat& targetFft) {
    CV_Assert(warpedRoi.type() == CV_32FC1 && validRoi.type() == CV_32FC1 &&
              warpedRoi.size() == validRoi.size() && targetFft.type() == CV_32FC2);
    const cv::Mat sourceFft = translationSpectrum(warpedRoi.mul(validRoi), targetFft.size());
    cv::Mat rawSpectrum;
    cv::mulSpectrums(targetFft, sourceFft, rawSpectrum, 0, true);
    cv::Mat phaseSpectrum = rawSpectrum.clone();
    for (int y = 0; y < phaseSpectrum.rows; ++y) {
        cv::Vec2f* row = phaseSpectrum.ptr<cv::Vec2f>(y);
        for (int x = 0; x < phaseSpectrum.cols; ++x) {
            const float magnitude = std::max(std::hypot(row[x][0], row[x][1]), 1e-12f);
            row[x][0] /= magnitude;
            row[x][1] /= magnitude;
        }
    }
    cv::Mat rawCorr, phaseCorr;
    cv::dft(rawSpectrum, rawCorr, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    cv::dft(phaseSpectrum, phaseCorr, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    std::vector<TranslationPeak> peaks = correlationPeaks(rawCorr, warpedRoi.size(), 3);
    auto phasePeaks = correlationPeaks(phaseCorr, warpedRoi.size(), 3);
    peaks.insert(peaks.end(), phasePeaks.begin(), phasePeaks.end());
    return peaks;
}

struct NccCandidate {
    cv::Matx23d transform{};
    double ncc = -1.0;
    double mard = 1.0;
    double score = -std::numeric_limits<double>::infinity();
    int validPixels = 0;
};

// Score the complete affine transform on the same ROI used for NCC search.
// A warped validity image excludes only pixels outside the original frame.
static NccCandidate scoreNccCandidate(const cv::Mat& a, const cv::Mat& b,
                                      const cv::Rect& roi, const cv::Matx23d& g) {
    cv::Mat warped, validFloat;
    cv::warpAffine(a, warped, cv::Mat(g), a.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat ones(a.size(), CV_32F, cv::Scalar(1));
    cv::warpAffine(ones, validFloat, cv::Mat(g), a.size(), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(0));
    double sumA = 0.0, sumB = 0.0, sumAA = 0.0, sumBB = 0.0;
    double sumAB = 0.0, sumMard = 0.0;
    int count = 0;
    for (int y = roi.y; y < roi.br().y; ++y) for (int x = roi.x; x < roi.br().x; ++x) {
        if (validFloat.at<float>(y, x) < 0.999f) continue;
        const double av = warped.at<float>(y, x), bv = b.at<float>(y, x);
        sumA += av; sumB += bv; sumAA += av * av;
        sumBB += bv * bv; sumAB += av * bv;
        sumMard += 1.0 - std::exp(-std::abs(av - bv) / 0.06);
        ++count;
    }
    NccCandidate result;
    result.transform = g;
    result.validPixels = count;
    if (count < 3) return result;
    const double varA = sumAA - sumA * sumA / count;
    const double varB = sumBB - sumB * sumB / count;
    if (varA <= 1e-8 || varB <= 1e-8) return result;
    result.ncc = std::clamp((sumAB - sumA * sumB / count) /
                            std::sqrt(varA * varB), -1.0, 1.0);
    result.mard = sumMard / count;
    result.score = result.ncc - 0.2 * result.mard;
    return result;
}

// Returns the highest-scoring 2x3 affine initializer. No ECC, background mask,
// overlap penalty, or minimum-overlap ratio is used.
cv::Matx23d estimateInitialAffineNcc(const cv::Mat& prevMip,
                                      const cv::Mat& currMip,
                                      FourierCache& cache,
                                      uint64_t prevFrameId,
                                      uint64_t currFrameId,
                                      const StageSink& stage) {
    if (prevMip.empty() || currMip.empty() || prevMip.type() != CV_32FC1 ||
        currMip.type() != CV_32FC1 || prevMip.size() != currMip.size() ||
        prevMip.rows < 16 || prevMip.cols < 16)
        throw std::invalid_argument("Expected same-size CV_32FC1 mip4 frames, at least 16x16");
    const int w = prevMip.cols, h = prevMip.rows;
    const cv::Rect roi = searchRois(w, h).front();
    auto start = SteadyClock::now();
    const FourierFrame& previous = cache.frame(prevFrameId, prevMip, roi);
    const cv::Mat previousPolar = previous.polar;
    const cv::Mat previousFft = previous.polarFft;
    const bool previousFlat = previous.polarFlat;
    if (stage) stage("Previous-frame polar cache", start);
    start = SteadyClock::now();
    const FourierFrame& current = cache.frame(currFrameId, currMip, roi);
    const double radialStep = cache.geometry(roi.size()).radialStep;
    if (stage) stage("Current-frame polar cache", start);
    start = SteadyClock::now();
    std::vector<LinearSeed> seeds{{0.0, 1.0, "identity"}};
    for (const auto& peak : phaseCandidates(previousPolar, current.polar, kPhaseTop,
                                            false, nullptr, &previousFft, &current.polarFft,
                                            &previousFlat, &current.polarFlat)) {
        const double angle = -peak.dy;
        const double scale = std::exp(-peak.dx * radialStep);
        if (std::abs(angle) > 65.0 || scale <= 0.68 || scale >= 1.45) continue;
        bool duplicate = false;
        for (const auto& seed : seeds)
            if (std::abs(angle - seed.angle) <= 0.5 &&
                std::abs(scale - seed.scale) <= 0.012) duplicate = true;
        if (!duplicate) seeds.push_back({angle, scale, "Fourier-Mellin"});
    }
    if (stage) stage("Polar phase correlation and seeds", start);
    start = SteadyClock::now();
    const cv::Size translationFftSize(
        cv::getOptimalDFTSize(2 * roi.width - 1),
        cv::getOptimalDFTSize(2 * roi.height - 1));
    const cv::Mat targetFft = translationSpectrum(currMip(roi), translationFftSize);
    if (stage) stage("Prepare target ROI FFT", start);
    NccCandidate best;
    for (const auto& seed : seeds) {
        start = SteadyClock::now();
        const cv::Matx23d base = makeLinear(seed.angle, seed.scale, w, h);
        cv::Mat warped, validFloat;
        cv::warpAffine(prevMip, warped, cv::Mat(base), prevMip.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::Mat ones(prevMip.size(), CV_32F, cv::Scalar(1));
        cv::warpAffine(ones, validFloat, cv::Mat(base), prevMip.size(), cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::Mat validRoi;
        cv::compare(validFloat(roi), 0.999, validRoi, cv::CMP_GE);
        validRoi.convertTo(validRoi, CV_32F, 1.0 / 255.0);
        if (stage) stage("Warp seed and validity", start);
        start = SteadyClock::now();
        const auto shifts = translationPeaks(warped(roi), validRoi, targetFft);
        if (stage) stage("Raw and phase translation peaks", start);
        for (const auto& shift : shifts) {
            cv::Matx23d g = base;
            g(0, 2) += shift.dx;
            g(1, 2) += shift.dy;
            start = SteadyClock::now();
            NccCandidate candidate = scoreNccCandidate(prevMip, currMip, roi, g);
            if (stage) stage("Final NCC and MARD candidate score", start);
            if (candidate.score > best.score) best = candidate;
        }
    }
    return std::isfinite(best.score) ? best.transform : makeLinear(0.0, 1.0, w, h);
}

cv::Matx23d estimateInitialAffineNcc(const cv::Mat& prevMip,
                                      const cv::Mat& currMip,
                                      FourierCache& cache,
                                      uint64_t prevFrameId,
                                      uint64_t currFrameId) {
    return estimateInitialAffineNcc(prevMip, currMip, cache, prevFrameId,
                                    currFrameId, StageSink{});
}

// One-pair convenience API; use the cached overload for consecutive frames.
cv::Matx23d estimateInitialAffineNcc(const cv::Mat& prevMip, const cv::Mat& currMip) {
    FourierCache cache;
    return estimateInitialAffineNcc(prevMip, currMip, cache, 0, 1);
}

} // namespace hcpu::fourier

struct FourierNccStream {
    cv::Mat frame[2];
    uint64_t frameId[2] = {0, 0};
    int previousSlot = -1;
    uint64_t nextId = 1;
    hcpu::fourier::FourierCache cache;
};

extern "C" FourierNccStream* fourier_ncc_create(void) {
    try { return new FourierNccStream; }
    catch (...) { return nullptr; }
}

extern "C" void fourier_ncc_destroy(FourierNccStream* stream) { delete stream; }

extern "C" void fourier_ncc_reset(FourierNccStream* stream) {
    if (!stream) return;
    stream->frame[0].release();
    stream->frame[1].release();
    stream->frameId[0] = stream->frameId[1] = 0;
    stream->previousSlot = -1;
    stream->nextId = 1;
    stream->cache = hcpu::fourier::FourierCache{};
}

static int fourierNccPush(FourierNccStream* stream, const void* gray,
                          size_t strideBytes, int width, int height,
                          int pixelType, double outMatrix[6]) {
    const size_t bytesPerPixel = pixelType == CV_32F ? sizeof(float) : 1;
    if (!stream || !gray || !outMatrix || width < 16 || height < 16 ||
        size_t(width) > SIZE_MAX / bytesPerPixel ||
        strideBytes < size_t(width) * bytesPerPixel) return -1;
    if (stream->previousSlot >= 0 &&
        stream->frame[stream->previousSlot].size() != cv::Size(width, height)) return -1;
    const int incomingSlot = stream->previousSlot == 0 ? 1 : 0;
    const uint64_t incomingId = stream->nextId++;
    try {
        const cv::Mat input(height, width, pixelType,
                            const_cast<void*>(gray), strideBytes);
        if (pixelType == CV_32F) input.copyTo(stream->frame[incomingSlot]);
        else input.convertTo(stream->frame[incomingSlot], CV_32F, 1.0 / 255.0);
        if (stream->previousSlot < 0) {
            const cv::Rect roi = hcpu::fourier::searchRois(width, height).front();
            stream->cache.frame(incomingId, stream->frame[incomingSlot], roi);
            stream->frameId[incomingSlot] = incomingId;
            stream->previousSlot = incomingSlot;
            return 0;
        }
        const int oldSlot = stream->previousSlot;
        const cv::Matx23d matrix = hcpu::fourier::estimateInitialAffineNcc(
            stream->frame[oldSlot], stream->frame[incomingSlot], stream->cache,
            stream->frameId[oldSlot], incomingId);
        for (int i = 0; i < 6; ++i) outMatrix[i] = matrix.val[i];
        stream->frameId[incomingSlot] = incomingId;
        stream->previousSlot = incomingSlot;
        return 1;
    } catch (...) {
        // A failed call must not leave a cached frame with a reused ID.
        stream->cache = hcpu::fourier::FourierCache{};
        return -2;
    }
}

extern "C" int fourier_ncc_push_f32(FourierNccStream* stream, const float* gray,
                                     size_t strideBytes, int width, int height,
                                     double outMatrix[6]) {
    return fourierNccPush(stream, gray, strideBytes, width, height, CV_32F, outMatrix);
}

extern "C" int fourier_ncc_push_u8(FourierNccStream* stream, const unsigned char* gray,
                                    size_t strideBytes, int width, int height,
                                    double outMatrix[6]) {
    return fourierNccPush(stream, gray, strideBytes, width, height, CV_8U, outMatrix);
}
