#include "image_process.h"
#include <iostream>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

using namespace std;

namespace {

inline void pack_bgr_to_rgb_planar_u8(const cv::Mat& img, int width, int height, uint8_t* dst) {
    cv::Mat cont = img.isContinuous() ? img : img.clone();
    const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
    uint8_t* p_r = dst;
    uint8_t* p_g = dst + plane;
    uint8_t* p_b = dst + 2 * plane;
    for (int h = 0; h < height; ++h) {
        const uint8_t* row = cont.ptr<uint8_t>(h);
        const size_t off = static_cast<size_t>(h) * static_cast<size_t>(width);
        int w = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; w + 16 <= width; w += 16) {
            uint8x16x3_t v = vld3q_u8(row + 3 * w);
            vst1q_u8(p_r + off + w, v.val[2]);
            vst1q_u8(p_g + off + w, v.val[1]);
            vst1q_u8(p_b + off + w, v.val[0]);
        }
#endif
        for (; w < width; ++w) {
            p_r[off + w] = row[3 * w + 2];
            p_g[off + w] = row[3 * w + 1];
            p_b[off + w] = row[3 * w + 0];
        }
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
inline float32x4_t neon_fast_exp4_f32(float32x4_t x) {
    const float32x4_t c0 = vdupq_n_f32(12102203.1616540672f);
    const float32x4_t c1 = vdupq_n_f32(1064807160.56887296f);
    float32x4_t v = vfmaq_f32(c1, c0, vmaxq_f32(x, vdupq_n_f32(-87.0f)));
    return vreinterpretq_f32_s32(vcvtq_s32_f32(v));
}
#endif

}  // namespace

// LightStereo预处理函数
void lightstereo_preprocess(const cv::Mat& left_img, const cv::Mat& right_img, 
                           const ModelMeta meta,
                           uint8_t* left_buffer, uint8_t* right_buffer)
{
    if (meta.input_tensors.size() < 2) {
        std::cerr << "Error: Expected 2 input tensors for LightStereo" << std::endl;
        return;
    }
    
    const auto& input_tensor = meta.input_tensors[0]; // 假设两个输入张量规格相同
    int target_width = input_tensor.width;
    int target_height = input_tensor.height;
    int channels = input_tensor.channels;
    
    std::cout << "Target size: " << target_width << "x" << target_height << "x" << channels << std::endl;
    
    cv::Mat left_resized, right_resized;
    cv::resize(left_img, left_resized, cv::Size(target_width, target_height));
    cv::resize(right_img, right_resized, cv::Size(target_width, target_height));

    if (channels == 3) {
        pack_bgr_to_rgb_planar_u8(left_resized, target_width, target_height, left_buffer);
        pack_bgr_to_rgb_planar_u8(right_resized, target_width, target_height, right_buffer);
    } else {
        for (int c = 0; c < channels; c++) {
            for (int h = 0; h < target_height; h++) {
                for (int w = 0; w < target_width; w++) {
                    int src_idx = h * target_width * channels + w * channels + (2 - c);
                    int dst_idx = c * target_width * target_height + h * target_width + w;
                    left_buffer[dst_idx] = left_resized.data[src_idx];
                    right_buffer[dst_idx] = right_resized.data[src_idx];
                }
            }
        }
    }
    
    std::cout << "LightStereo preprocessing completed" << std::endl;
}


static void stereo_output_layout(const bsnn_tensor_attr& attr, int& depth, int& width,
                                 int& height, int& pitch_d, int& pitch_w)
{
    const bool dwh = (attr.dorder == BSNN_TENSOR_DWH);
    if (dwh) {
        depth = static_cast<int>(attr.dims[0]);
        width = static_cast<int>(attr.dims[1]);
        height = static_cast<int>(attr.dims[2]);
        pitch_d = static_cast<int>(attr.pitches[0]);
        pitch_w = static_cast<int>(attr.pitches[1]);
        if (pitch_d < depth) pitch_d = depth;
        if (pitch_w < width) pitch_w = width;
    } else {
        width = static_cast<int>(attr.dims[0]);
        height = static_cast<int>(attr.dims[1]);
        depth = static_cast<int>(attr.dims[2]);
        pitch_w = static_cast<int>(attr.pitches[0]);
        pitch_d = depth;
        if (pitch_w < width) pitch_w = width;
    }
}

static size_t stereo_output_index(bool dwh, int d, int w, int h, int height,
                                  int pitch_d, int pitch_w)
{
    if (dwh) {
        return static_cast<size_t>(h) * static_cast<size_t>(pitch_w) * static_cast<size_t>(pitch_d) +
               static_cast<size_t>(w) * static_cast<size_t>(pitch_d) +
               static_cast<size_t>(d);
    }
    return (static_cast<size_t>(d) * static_cast<size_t>(height) + static_cast<size_t>(h)) *
               static_cast<size_t>(pitch_w) +
           static_cast<size_t>(w);
}

static std::vector<float> stereo_dequant_scales(const bsnn_tensor_attr& attr,
                                                const std::vector<float>& meta_scales,
                                                int depth)
{
    std::vector<float> runtime = BSNN_MODEL::QuantScales(attr);
    const bool runtime_missing = runtime.empty() ||
                                 (runtime.size() == 1 && runtime[0] == 1.0f);
    const std::vector<float>& src = (runtime_missing && !meta_scales.empty()) ? meta_scales : runtime;
    std::vector<float> scales(static_cast<size_t>(depth), 1.0f);
    if (src.empty()) {
        return scales;
    }
    if (src.size() == 1) {
        std::fill(scales.begin(), scales.end(), src[0]);
        return scales;
    }
    for (int d = 0; d < depth; ++d) {
        scales[static_cast<size_t>(d)] = (d < static_cast<int>(src.size())) ? src[static_cast<size_t>(d)] : src[0];
    }
    return scales;
}

static inline float fast_exp_lightstereo(float x)
{
    union {
        uint32_t i;
        float f;
    } v;
    v.i = static_cast<uint32_t>(12102203.1616540672f * x + 1064807160.56887296f);
    return v.f;
}

void lightstereo_process_output(const BSNN_MODEL& model, cv::Mat& disparity_map)
{
    if (model.GetOutputTensorCount() < 1) {
        std::cerr << "Error: Expected at least 1 output tensor for LightStereo" << std::endl;
        return;
    }

    constexpr float kMaxDisp = 192.0f;

    // 2-output sliced LightStereo: two [9, W, H] (DWH) or [W, H, 9] (WHD) logits tensors
    // from Clip_1444 and Clip_1416. Compute dual-softmax dot product on CPU.
    if (model.GetOutputTensorCount() >= 2) {
        const auto& output0 = model.GetOutputAttrs()[0];
        const auto& output1 = model.GetOutputAttrs()[1];
        const uint8_t* out0_raw = model.OutputVa(0);
        const uint8_t* out1_raw = model.OutputVa(1);
        if (!out0_raw || !out1_raw) {
            std::cerr << "Error: LightStereo dual output va is NULL" << std::endl;
            return;
        }

        int depth0 = 0, width0 = 0, height0 = 0, pitchD0 = 0, pitchW0 = 0;
        int depth1 = 0, width1 = 0, height1 = 0, pitchD1 = 0, pitchW1 = 0;
        stereo_output_layout(output0, depth0, width0, height0, pitchD0, pitchW0);
        stereo_output_layout(output1, depth1, width1, height1, pitchD1, pitchW1);

        const bool dwh0 = (output0.dorder == BSNN_TENSOR_DWH);
        const bool dwh1 = (output1.dorder == BSNN_TENSOR_DWH);
        const bool s16_0 = (output0.dtype == BSNN_TENSOR_INT16);
        const bool s16_1 = (output1.dtype == BSNN_TENSOR_INT16);
        const size_t elem0 = s16_0 ? 2 : 1;
        const size_t elem1 = s16_1 ? 2 : 1;

        if (dwh0 && static_cast<size_t>(pitchD0) * static_cast<size_t>(pitchW0) * static_cast<size_t>(height0) * elem0 > static_cast<size_t>(output0.size)) {
            pitchD0 = static_cast<int>(static_cast<size_t>(pitchD0) / elem0);
        }
        if (dwh1 && static_cast<size_t>(pitchD1) * static_cast<size_t>(pitchW1) * static_cast<size_t>(height1) * elem1 > static_cast<size_t>(output1.size)) {
            pitchD1 = static_cast<int>(static_cast<size_t>(pitchD1) / elem1);
        }

        std::cout << "Dual output tensors: " << depth0 << "x" << width0 << "x" << height0
                  << " dorder=(" << output0.dorder << "," << output1.dorder << ")"
                  << " pitchD=(" << pitchD0 << "," << pitchD1 << ")"
                  << " dtype=(" << output0.dtype << "," << output1.dtype << ")" << std::endl;

        const auto& meta = model.GetModelMeta();
        const std::vector<float> empty_scales;
        const std::vector<float>& meta0 = (!meta.output_tensors.empty()) ? meta.output_tensors[0].dequant_scale : empty_scales;
        const std::vector<float>& meta1 = (meta.output_tensors.size() > 1) ? meta.output_tensors[1].dequant_scale : empty_scales;
        const std::vector<float> scales0 = stereo_dequant_scales(output0, meta0, depth0);
        const std::vector<float> scales1 = stereo_dequant_scales(output1, meta1, depth1);

        disparity_map.create(height0, width0, CV_32F);
        const int8_t* out0_s8 = reinterpret_cast<const int8_t*>(out0_raw);
        const int8_t* out1_s8 = reinterpret_cast<const int8_t*>(out1_raw);
        const int16_t* out0_s16 = reinterpret_cast<const int16_t*>(out0_raw);
        const int16_t* out1_s16 = reinterpret_cast<const int16_t*>(out1_raw);

        // Fast LUT path for INT8 DWH (standard BSTNNX 8.3.1 sliced output)
        if (!s16_0 && !s16_1 && dwh0 && dwh1) {
            std::vector<float> lut0(static_cast<size_t>(depth0) * 256);
            std::vector<float> lut1(static_cast<size_t>(depth1) * 256);
            for (int d = 0; d < depth0; ++d) {
                for (int u = 0; u < 256; ++u) {
                    lut0[static_cast<size_t>(d) * 256 + u] = static_cast<float>(static_cast<int8_t>(u)) * scales0[d];
                    lut1[static_cast<size_t>(d) * 256 + u] = static_cast<float>(static_cast<int8_t>(u)) * scales1[d];
                }
            }
            const size_t strideH0 = static_cast<size_t>(pitchW0) * static_cast<size_t>(pitchD0);
            const size_t strideW0 = static_cast<size_t>(pitchD0);
            const size_t strideH1 = static_cast<size_t>(pitchW1) * static_cast<size_t>(pitchD1);
            const size_t strideW1 = static_cast<size_t>(pitchD1);
            std::vector<float> v0(depth0), v1(depth1);

            for (int h = 0; h < height0; ++h) {
                float* dst_row = disparity_map.ptr<float>(h);
                const size_t baseH0 = static_cast<size_t>(h) * strideH0;
                const size_t baseH1 = static_cast<size_t>(h) * strideH1;
                int w = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (depth0 <= 16) {
                    const float32x4_t v_maxdisp = vdupq_n_f32(kMaxDisp);
                    for (; w + 4 <= width0; w += 4) {
                        const uint8_t* p00 = out0_raw + baseH0 + static_cast<size_t>(w + 0) * strideW0;
                        const uint8_t* p01 = out0_raw + baseH0 + static_cast<size_t>(w + 1) * strideW0;
                        const uint8_t* p02 = out0_raw + baseH0 + static_cast<size_t>(w + 2) * strideW0;
                        const uint8_t* p03 = out0_raw + baseH0 + static_cast<size_t>(w + 3) * strideW0;
                        const uint8_t* p10 = out1_raw + baseH1 + static_cast<size_t>(w + 0) * strideW1;
                        const uint8_t* p11 = out1_raw + baseH1 + static_cast<size_t>(w + 1) * strideW1;
                        const uint8_t* p12 = out1_raw + baseH1 + static_cast<size_t>(w + 2) * strideW1;
                        const uint8_t* p13 = out1_raw + baseH1 + static_cast<size_t>(w + 3) * strideW1;
                        float32x4_t a0[16], a1[16];
                        float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = vdupq_n_f32(-1e30f);
                        for (int d = 0; d < depth0; ++d) {
                            const float* ld0 = &lut0[static_cast<size_t>(d) * 256];
                            const float* ld1 = &lut1[static_cast<size_t>(d) * 256];
                            float32x4_t q0 = {ld0[p00[d]], ld0[p01[d]], ld0[p02[d]], ld0[p03[d]]};
                            float32x4_t q1 = {ld1[p10[d]], ld1[p11[d]], ld1[p12[d]], ld1[p13[d]]};
                            a0[d] = q0;
                            a1[d] = q1;
                            m0 = vmaxq_f32(m0, q0);
                            m1 = vmaxq_f32(m1, q1);
                        }
                        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), sp = vdupq_n_f32(0.0f);
                        for (int d = 0; d < depth0; ++d) {
                            float32x4_t e0 = neon_fast_exp4_f32(vsubq_f32(a0[d], m0));
                            float32x4_t e1 = neon_fast_exp4_f32(vsubq_f32(a1[d], m1));
                            s0 = vaddq_f32(s0, e0);
                            s1 = vaddq_f32(s1, e1);
                            sp = vfmaq_f32(sp, e0, e1);
                        }
                        float32x4_t denom = vmulq_f32(s0, s1);
                        uint32x4_t nz = vcgtq_f32(denom, vdupq_n_f32(0.0f));
                        float32x4_t disp = vbslq_f32(nz, vmulq_f32(vdivq_f32(sp, denom), v_maxdisp), vdupq_n_f32(0.0f));
                        vst1q_f32(dst_row + w, disp);
                    }
                }
#endif
                for (; w < width0; ++w) {
                    const size_t base0 = baseH0 + static_cast<size_t>(w) * strideW0;
                    const size_t base1 = baseH1 + static_cast<size_t>(w) * strideW1;
                    float max0 = -std::numeric_limits<float>::infinity();
                    float max1 = -std::numeric_limits<float>::infinity();
                    for (int d = 0; d < depth0; ++d) {
                        const float vv0 = lut0[static_cast<size_t>(d) * 256 + out0_raw[base0 + d]];
                        const float vv1 = lut1[static_cast<size_t>(d) * 256 + out1_raw[base1 + d]];
                        v0[d] = vv0;
                        v1[d] = vv1;
                        if (vv0 > max0) max0 = vv0;
                        if (vv1 > max1) max1 = vv1;
                    }
                    float sum0 = 0.0f, sum1 = 0.0f, sumProd = 0.0f;
                    for (int d = 0; d < depth0; ++d) {
                        const float e0 = fast_exp_lightstereo(v0[d] - max0);
                        const float e1 = fast_exp_lightstereo(v1[d] - max1);
                        sum0 += e0;
                        sum1 += e1;
                        sumProd += e0 * e1;
                    }
                    const float dot = (sum0 > 0.0f && sum1 > 0.0f) ? (sumProd / (sum0 * sum1)) : 0.0f;
                    dst_row[w] = dot * kMaxDisp;
                }
            }
        } else {
            const size_t strideH0 = static_cast<size_t>(pitchW0) * static_cast<size_t>(pitchD0);
            const size_t strideW0 = static_cast<size_t>(pitchD0);
            const size_t strideH1 = static_cast<size_t>(pitchW1) * static_cast<size_t>(pitchD1);
            const size_t strideW1 = static_cast<size_t>(pitchD1);
            std::vector<float> v0(depth0), v1(depth1);
            for (int h = 0; h < height0; ++h) {
                float* dst_row = disparity_map.ptr<float>(h);
                int w = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (dwh0 && dwh1 && depth0 <= 16) {
                    const size_t baseH0 = static_cast<size_t>(h) * strideH0;
                    const size_t baseH1 = static_cast<size_t>(h) * strideH1;
                    const float32x4_t v_maxdisp = vdupq_n_f32(kMaxDisp);
                    for (; w + 4 <= width0; w += 4) {
                        const size_t off0 = baseH0 + static_cast<size_t>(w) * strideW0;
                        const size_t off1 = baseH1 + static_cast<size_t>(w) * strideW1;
                        float32x4_t a0[16], a1[16];
                        float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = vdupq_n_f32(-1e30f);
                        for (int d = 0; d < depth0; ++d) {
                            float32x4_t raw0 = s16_0
                                ? float32x4_t{static_cast<float>(out0_s16[off0 + d]),
                                              static_cast<float>(out0_s16[off0 + strideW0 + d]),
                                              static_cast<float>(out0_s16[off0 + 2 * strideW0 + d]),
                                              static_cast<float>(out0_s16[off0 + 3 * strideW0 + d])}
                                : float32x4_t{static_cast<float>(out0_s8[off0 + d]),
                                              static_cast<float>(out0_s8[off0 + strideW0 + d]),
                                              static_cast<float>(out0_s8[off0 + 2 * strideW0 + d]),
                                              static_cast<float>(out0_s8[off0 + 3 * strideW0 + d])};
                            float32x4_t raw1 = s16_1
                                ? float32x4_t{static_cast<float>(out1_s16[off1 + d]),
                                              static_cast<float>(out1_s16[off1 + strideW1 + d]),
                                              static_cast<float>(out1_s16[off1 + 2 * strideW1 + d]),
                                              static_cast<float>(out1_s16[off1 + 3 * strideW1 + d])}
                                : float32x4_t{static_cast<float>(out1_s8[off1 + d]),
                                              static_cast<float>(out1_s8[off1 + strideW1 + d]),
                                              static_cast<float>(out1_s8[off1 + 2 * strideW1 + d]),
                                              static_cast<float>(out1_s8[off1 + 3 * strideW1 + d])};
                            float32x4_t q0 = vmulq_n_f32(raw0, scales0[d]);
                            float32x4_t q1 = vmulq_n_f32(raw1, scales1[d]);
                            a0[d] = q0;
                            a1[d] = q1;
                            m0 = vmaxq_f32(m0, q0);
                            m1 = vmaxq_f32(m1, q1);
                        }
                        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), sp = vdupq_n_f32(0.0f);
                        for (int d = 0; d < depth0; ++d) {
                            float32x4_t e0 = neon_fast_exp4_f32(vsubq_f32(a0[d], m0));
                            float32x4_t e1 = neon_fast_exp4_f32(vsubq_f32(a1[d], m1));
                            s0 = vaddq_f32(s0, e0);
                            s1 = vaddq_f32(s1, e1);
                            sp = vfmaq_f32(sp, e0, e1);
                        }
                        float32x4_t denom = vmulq_f32(s0, s1);
                        uint32x4_t nz = vcgtq_f32(denom, vdupq_n_f32(0.0f));
                        float32x4_t disp = vbslq_f32(nz, vmulq_f32(vdivq_f32(sp, denom), v_maxdisp), vdupq_n_f32(0.0f));
                        vst1q_f32(dst_row + w, disp);
                    }
                }
#endif
                for (; w < width0; ++w) {
                    float max0 = -std::numeric_limits<float>::infinity();
                    float max1 = -std::numeric_limits<float>::infinity();
                    for (int d = 0; d < depth0; ++d) {
                        const size_t i0 = stereo_output_index(dwh0, d, w, h, height0, pitchD0, pitchW0);
                        const size_t i1 = stereo_output_index(dwh1, d, w, h, height1, pitchD1, pitchW1);
                        const float vv0 = (s16_0 ? static_cast<float>(out0_s16[i0]) : static_cast<float>(out0_s8[i0])) * scales0[d];
                        const float vv1 = (s16_1 ? static_cast<float>(out1_s16[i1]) : static_cast<float>(out1_s8[i1])) * scales1[d];
                        v0[d] = vv0;
                        v1[d] = vv1;
                        if (vv0 > max0) max0 = vv0;
                        if (vv1 > max1) max1 = vv1;
                    }
                    float sum0 = 0.0f, sum1 = 0.0f, sumProd = 0.0f;
                    for (int d = 0; d < depth0; ++d) {
                        const float e0 = fast_exp_lightstereo(v0[d] - max0);
                        const float e1 = fast_exp_lightstereo(v1[d] - max1);
                        sum0 += e0;
                        sum1 += e1;
                        sumProd += e0 * e1;
                    }
                    const float dot = (sum0 > 0.0f && sum1 > 0.0f) ? (sumProd / (sum0 * sum1)) : 0.0f;
                    dst_row[w] = dot * kMaxDisp;
                }
            }
        }
        std::cout << "LightStereo post-processing completed (dual-output softmax)" << std::endl;
        return;
    }

    // 1-output fallback (unsliced model)
    const auto& output0 = model.GetOutputAttrs()[0];
    const uint8_t* out0_data = model.OutputVa(0);
    if (!out0_data) {
        std::cerr << "Error: LightStereo output va is NULL" << std::endl;
        return;
    }

    size_t elem_size = 1;
    const bool dtype_16bit = (output0.dtype == BSNN_TENSOR_INT16 ||
                              output0.dtype == BSNN_TENSOR_UINT16 ||
                              output0.dtype == BSNN_TENSOR_FP16);
    if (dtype_16bit) elem_size = 2;

    int depth = 0, width = 0, height = 0, pitchD0 = 0, pitchW0 = 0;
    stereo_output_layout(output0, depth, width, height, pitchD0, pitchW0);
    (void)depth; (void)pitchD0;

    std::cout << "Output tensor size: " << width << "x" << height
              << " dorder=" << output0.dorder << " pitchW=" << pitchW0
              << " dtype=" << output0.dtype << " elem_size=" << elem_size
              << " bytes=" << output0.size << std::endl;

    int row_stride = pitchW0;
    if (static_cast<size_t>(pitchW0) * static_cast<size_t>(height) * elem_size >
        static_cast<size_t>(output0.size)) {
        row_stride = static_cast<int>(static_cast<size_t>(pitchW0) / elem_size);
    }

    const auto& meta = model.GetModelMeta();
    const std::vector<float> empty_scales;
    const std::vector<float>& meta0 =
        (!meta.output_tensors.empty()) ? meta.output_tensors[0].dequant_scale : empty_scales;
    const std::vector<float> scales0 = stereo_dequant_scales(output0, meta0, 1);
    const float dequant = scales0.empty() ? (1.0f / 256.0f) : scales0[0];

    disparity_map.create(height, width, CV_32F);
    const int16_t* out0_s16 = reinterpret_cast<const int16_t*>(out0_data);
    const float mul = dequant * kMaxDisp;
    for (int h = 0; h < height; ++h) {
        float* dst_row = disparity_map.ptr<float>(h);
        const size_t row_off = static_cast<size_t>(h) * static_cast<size_t>(row_stride);
        int w = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (output0.dtype == BSNN_TENSOR_INT16) {
            for (; w + 8 <= width; w += 8) {
                int16x8_t v = vld1q_s16(out0_s16 + row_off + w);
                vst1q_f32(dst_row + w, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), mul));
                vst1q_f32(dst_row + w + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), mul));
            }
        } else if (!dtype_16bit) {
            for (; w + 8 <= width; w += 8) {
                uint16x8_t v16 = vmovl_u8(vld1_u8(out0_data + row_off + w));
                vst1q_f32(dst_row + w, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(v16))), mul));
                vst1q_f32(dst_row + w + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(v16))), mul));
            }
        }
#endif
        for (; w < width; ++w) {
            float raw = dtype_16bit ? static_cast<float>(out0_s16[row_off + w])
                                    : static_cast<float>(out0_data[row_off + w]);
            dst_row[w] = raw * mul;
        }
    }

    std::cout << "LightStereo post-processing completed (single-output disparity)" << std::endl;
}

// 视差图颜色映射函数 (参考Python代码的disp_to_color和disp_map函数)
cv::Mat create_disparity_colormap(const cv::Mat& disparity, float max_disp)
{
    static struct DispColorLut {
        uint8_t bgr[1024][3];
        DispColorLut() {
            const float bin_map[8][3] = {
                {0,0,0}, {0,0,1}, {1,0,0}, {1,0,1},
                {0,1,0}, {0,1,1}, {1,1,0}, {1,1,1}
            };
            float bins[7] = {114.0f, 185.0f, 114.0f, 174.0f, 114.0f, 185.0f, 114.0f};
            float cbins[7];
            cbins[0] = bins[0];
            for (int i = 1; i < 7; i++) cbins[i] = cbins[i - 1] + bins[i];
            float total = cbins[6];
            for (int i = 0; i < 7; i++) {
                bins[i] /= total;
                if (i < 6) cbins[i] /= total;
            }
            for (int idx = 0; idx < 1024; ++idx) {
                float disp_val = static_cast<float>(idx) / 1023.0f;
                int bin_idx = 0;
                while (bin_idx < 6 && disp_val > cbins[bin_idx]) bin_idx++;
                float prev_cbin = (bin_idx == 0) ? 0.0f : cbins[bin_idx - 1];
                float ratio = (disp_val - prev_cbin) / bins[bin_idx];
                for (int c = 0; c < 3; c++) {
                    float val = bin_map[bin_idx][c] * (1.0f - ratio) + bin_map[bin_idx + 1][c] * ratio;
                    bgr[idx][2 - c] = static_cast<uint8_t>(val * 255.0f);
                }
            }
        }
    } kLut;

    cv::Mat colormap(disparity.rows, disparity.cols, CV_8UC3);
    const float inv_max = (max_disp > 0.0f) ? (1023.0f / max_disp) : 0.0f;
    for (int i = 0; i < disparity.rows; i++) {
        const float* src = disparity.ptr<float>(i);
        uint8_t* dst = colormap.ptr<uint8_t>(i);
        int j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_max = vdupq_n_f32(1023.0f);
        for (; j + 4 <= disparity.cols; j += 4) {
            float32x4_t idx_f = vminq_f32(v_max, vmaxq_f32(v_zero, vmulq_n_f32(vld1q_f32(src + j), inv_max)));
            int32_t idx4[4];
            vst1q_s32(idx4, vcvtaq_s32_f32(idx_f));
            for (int k = 0; k < 4; ++k) {
                const uint8_t* c = kLut.bgr[idx4[k]];
                dst[3 * (j + k) + 0] = c[0];
                dst[3 * (j + k) + 1] = c[1];
                dst[3 * (j + k) + 2] = c[2];
            }
        }
#endif
        for (; j < disparity.cols; j++) {
            float scaled = std::max(0.0f, std::min(1023.0f, src[j] * inv_max));
            int idx = static_cast<int>(scaled + 0.5f);
            const uint8_t* c = kLut.bgr[idx];
            dst[3 * j + 0] = c[0];
            dst[3 * j + 1] = c[1];
            dst[3 * j + 2] = c[2];
        }
    }
    return colormap;
}
