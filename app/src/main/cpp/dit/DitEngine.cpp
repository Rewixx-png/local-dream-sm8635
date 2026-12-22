// libdit_engine.so: stable-diffusion.cpp behind the narrow DitEngine ABI.
//
// Everything specific to stable-diffusion.cpp and ggml stays on this side of
// the boundary, so the core never includes their headers and never links their
// objects. See include/DitEngine.h for the contract.

#include "DitEngine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-hexagon.h"
#include "stable-diffusion.h"

namespace {

// stable-diffusion.cpp installs progress, preview and log callbacks globally
// rather than per context, so the engine routes them through the generation
// that is currently running. Generations are serialized by g_gen_mutex, which
// makes "currently running" unambiguous.
std::mutex g_gen_mutex;

struct ActiveGeneration {
  dit_progress_cb progress = nullptr;
  dit_preview_cb preview = nullptr;
  void *user_data = nullptr;
  dit_ctx *ctx = nullptr;
  bool cancelled = false;
  bool sampling = false;
  int sampling_steps = 0;
};

ActiveGeneration g_active;

dit_log_cb g_log_cb = nullptr;
void *g_log_user_data = nullptr;

std::string g_create_error;

bool image_pixel_count(const sd_image_t &image, size_t *pixel_count) {
  if (!pixel_count || image.width == 0 || image.height == 0) return false;
  const size_t width = static_cast<size_t>(image.width);
  const size_t height = static_cast<size_t>(image.height);
  if (height > std::numeric_limits<size_t>::max() / width) return false;
  const size_t pixels = width * height;
  if (pixels > std::numeric_limits<size_t>::max() / 4) return false;
  *pixel_count = pixels;
  return true;
}

// Qwen Image 2.1 has a native RGBA VAE. Per-step preview callbacks still carry
// RGB, so composite straight alpha over white for previews only. The final
// result keeps the original RGBA allocation and channel count.
void image_to_rgb(const sd_image_t &image, size_t pixel_count, uint8_t *rgb) {
  if (image.channel == 3) {
    std::memcpy(rgb, image.data, pixel_count * 3);
    return;
  }

  for (size_t i = 0; i < pixel_count; ++i) {
    const uint8_t *rgba = image.data + i * 4;
    uint8_t *dst = rgb + i * 3;
    const unsigned alpha = rgba[3];
    for (size_t channel = 0; channel < 3; ++channel) {
      dst[channel] = static_cast<uint8_t>(
          (static_cast<unsigned>(rgba[channel]) * alpha +
           255u * (255u - alpha) + 127u) /
          255u);
    }
  }
}

}  // namespace

struct dit_ctx {
  sd_ctx_t *sd = nullptr;
  dit_model_kind kind = DIT_MODEL_Z_IMAGE;
  std::string last_error;
  int preview_interval = 0;
  std::string htp_dev_name;
  bool htp_lost = false;
  int compute_limit_mib = 0;
  bool compute_limit_hit = false;
};

namespace {

constexpr const char *kHtpSessionLostMsg =
    "htp_session_lost: the HTP (DSP) session was lost, most likely because the device ran out of "
    "memory at this resolution or prompt length. Use a smaller resolution or a shorter prompt, "
    "then reload the model.";

void forward_log(enum sd_log_level_t level, const char *text, void *) {
  // stable-diffusion.cpp uses the same global progress callback for model
  // loading, tiled VAE work and sampling. Its image pipeline emits these
  // messages immediately around sd->sample(), so use them to preserve the
  // stage across the otherwise phase-less callback ABI.
  if (g_active.ctx && text && std::strstr(text, "htp_compute_limit:")) {
    g_active.ctx->compute_limit_hit = true;
  }
  if (g_active.ctx && text) {
    if (std::strstr(text, "generating image:")) {
      g_active.sampling = true;
    } else if (std::strstr(text, "sampling completed") ||
               std::strstr(text, "Diffusion model sampling failed")) {
      g_active.sampling = false;
    }
  }
  if (g_log_cb) g_log_cb(static_cast<int>(level), text ? text : "", g_log_user_data);
}

void forward_progress(int step, int steps, float time, void *) {
  if (!g_active.progress) return;
  // A zero total marks non-sampling work. Still forward it so a disconnected
  // client can cancel a long VAE encode/decode or lazy parameter load, but do
  // not let those unrelated counters drive the UI progress bar.
  const int routed_steps =
      g_active.sampling && steps == g_active.sampling_steps ? steps : 0;
  if (!g_active.progress(step, routed_steps, time, g_active.user_data)) {
    // The callback asked to stop. sd_cancel_generation only takes effect at
    // the next step boundary, so record it for the generate() return path.
    g_active.cancelled = true;
    if (g_active.ctx && g_active.ctx->sd) sd_cancel_generation(g_active.ctx->sd, SD_CANCEL_ALL);
  }
}

void forward_preview(int step, int frame_count, sd_image_t *frames, bool, void *) {
  if (!g_active.preview || frame_count < 1 || !frames || !frames[0].data) return;
  const sd_image_t &frame = frames[0];
  size_t pixel_count = 0;
  if (!image_pixel_count(frame, &pixel_count)) return;
  if (frame.channel == 3) {
    g_active.preview(step, frame.data, static_cast<int>(frame.width),
                     static_cast<int>(frame.height), g_active.user_data);
    return;
  }
  if (frame.channel != 4) return;

  try {
    std::vector<uint8_t> rgb(pixel_count * 3);
    image_to_rgb(frame, pixel_count, rgb.data());
    g_active.preview(step, rgb.data(), static_cast<int>(frame.width),
                     static_cast<int>(frame.height), g_active.user_data);
  } catch (...) {
    // A preview is optional; allocation failure must not abort generation.
  }
}

namespace {

constexpr size_t kMiB = 1024 * 1024;
// Reserve 256 MiB for mappings outside the model manager (fences, op batches).
constexpr size_t kHtpBudgetHeadroom = 256 * kMiB;
// DiT activations at 1024x1024 (~975 MiB for Qwen Image 2.1).
constexpr size_t kDitComputeReserve = 1024 * kMiB;
// Compute-buffer ceiling on Hexagon v73 for non-Qwen DiTs (see PR #390).
constexpr int kHtpV73ComputeLimitMiB = 860;

struct HtpAutoConfig {
  std::string max_vram;
  bool params_disk = false;
  bool has_info = false;
  ggml_hexagon_dev_info info{};
};

const char *user_htp_compute_limit() {
  static const std::string value = [] {
    const char *env = std::getenv("LOCALDREAM_HTP_MAX_COMPUTE_MIB");
    return env ? std::string(env) : std::string();
  }();
  return value.empty() ? nullptr : value.c_str();
}

std::string diffusion_device_name(const char *backend_spec) {
  if (!backend_spec || !backend_spec[0]) return "HTP0";
  const std::string spec(backend_spec);
  if (spec.find('=') == std::string::npos) return spec;
  const std::string key = "diffusion=";
  size_t pos = spec.find(key);
  if (pos == std::string::npos) return "HTP0";
  pos += key.size();
  const size_t end = spec.find(',', pos);
  return spec.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
}

bool backend_uses_htp(const std::string &dev_name) {
  return dev_name.rfind("HTP", 0) == 0;
}

std::string rewrite_vae_backend_to_cpu(const std::string &spec) {
  if (spec.empty()) return "diffusion=HTP0,te=HTP0,vae=CPU";
  if (spec.find('=') == std::string::npos) {
    if (spec == "CPU") return spec;
    return "diffusion=" + spec + ",te=" + spec + ",vae=CPU";
  }
  const std::string key = "vae=";
  const size_t pos = spec.find(key);
  if (pos == std::string::npos) {
    return spec + ",vae=CPU";
  }
  const size_t val_start = pos + key.size();
  const size_t val_end = spec.find(',', val_start);
  std::string out = spec.substr(0, val_start) + "CPU";
  if (val_end != std::string::npos) out += spec.substr(val_end);
  return out;
}

bool vae_backend_is_cpu(const std::string &spec) {
  if (spec == "CPU") return true;
  const std::string key = "vae=";
  const size_t pos = spec.find(key);
  if (pos == std::string::npos) return false;
  const size_t val_start = pos + key.size();
  const size_t val_end = spec.find(',', val_start);
  const std::string val =
      spec.substr(val_start, val_end == std::string::npos ? std::string::npos : val_end - val_start);
  return val == "CPU";
}

bool htp_auto_configure(const dit_ctx_params *params, const std::string &backend_spec,
                        HtpAutoConfig *out) {
  const std::string dev_name = diffusion_device_name(backend_spec.c_str());
  if (!backend_uses_htp(dev_name)) return false;

  ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
  if (!dev) return false;
  ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
  const size_t dev_count = ggml_backend_reg_dev_count(reg);

  using get_info_fn = bool (*)(ggml_backend_dev_t, ggml_hexagon_dev_info *);
  auto get_info = reinterpret_cast<get_info_fn>(
      ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_dev_get_info"));
  if (get_info && get_info(dev, &out->info)) {
    out->has_info = true;
  } else {
    using get_vmem_fn = bool (*)(ggml_backend_dev_t, int *, size_t *);
    auto get_vmem = reinterpret_cast<get_vmem_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_dev_get_vmem"));
    int arch = 0;
    size_t vmem = 0;
    if (!get_vmem || !get_vmem(dev, &arch, &vmem)) return false;
    out->info.arch = arch;
    out->info.max_vmem = vmem;
    out->has_info = true;
  }

  // With a single HTP device, size --max-vram from the measured FastRPC window.
  if (dev_count < 2 && out->info.max_vmem > kHtpBudgetHeadroom) {
    const size_t budget = out->info.max_vmem - kHtpBudgetHeadroom;
    const double gib = std::floor(budget / (1024.0 * kMiB) * 1000.0) / 1000.0;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", gib);
    out->max_vram = buf;

    std::error_code ec;
    const auto dit_bytes = std::filesystem::file_size(params->diffusion_model_path, ec);
    out->params_disk = ec || dit_bytes + kDitComputeReserve > budget;
  }
  return true;
}

bool htp_session_lost(const std::string &dev_name) {
  if (dev_name.empty() || !backend_uses_htp(dev_name)) return false;
  ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
  if (!dev) return false;
  using lost_fn = bool (*)(ggml_backend_dev_t);
  auto is_lost = reinterpret_cast<lost_fn>(ggml_backend_reg_get_proc_address(
      ggml_backend_dev_backend_reg(dev), "ggml_backend_hexagon_dev_session_lost"));
  return is_lost && is_lost(dev);
}

bool validate_output_image(const sd_image_t &image, size_t pixel_count, std::string *err_out) {
  const char *skip = std::getenv("LOCALDREAM_DIT_SKIP_OUTPUT_CHECK");
  if (skip && std::atoi(skip) != 0) return true;

  uint8_t min_v = 255;
  uint8_t max_v = 0;
  double sum = 0.0;
  double sum_sq = 0.0;
  const uint32_t ch = image.channel;
  const size_t sample_count = pixel_count * 3;
  for (size_t i = 0; i < pixel_count; ++i) {
    const uint8_t *px = image.data + i * ch;
    for (int c = 0; c < 3; ++c) {
      const uint8_t v = px[c];
      if (v < min_v) min_v = v;
      if (v > max_v) max_v = v;
      sum += static_cast<double>(v);
      sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
  }
  const double mean = sum / std::max<size_t>(sample_count, 1);
  const double var = std::max(0.0, sum_sq / std::max<size_t>(sample_count, 1) - mean * mean);
  const double stddev = std::sqrt(var);

  char stats_msg[192];
  std::snprintf(stats_msg, sizeof(stats_msg),
                "DitEngine: output %ux%ux%u rgb stats: min=%u max=%u mean=%.1f std=%.2f\n",
                image.width, image.height, image.channel,
                static_cast<unsigned>(min_v), static_cast<unsigned>(max_v), mean, stddev);
  forward_log(SD_LOG_INFO, stats_msg, nullptr);

  if (max_v == 0 || max_v == min_v || stddev < 0.05) {
    if (err_out) {
      char err_buf[320];
      std::snprintf(
          err_buf, sizeof(err_buf),
          "dit_corrupt_output: generated image is blank or constant (min=%u max=%u mean=%.1f "
          "std=%.2f). Check HMX/NPU backend compatibility or switch to CPU fallback.",
          static_cast<unsigned>(min_v), static_cast<unsigned>(max_v), mean, stddev);
      *err_out = err_buf;
    }
    return false;
  }
  return true;
}

}  // namespace

dit_ctx *engine_create(const dit_ctx_params *params) {
  g_create_error.clear();
  if (!params || !params->diffusion_model_path || !params->llm_path || !params->vae_path) {
    g_create_error = "missing model paths";
    return nullptr;
  }

  sd_ctx_params_t sd_params;
  sd_ctx_params_init(&sd_params);
  sd_params.diffusion_model_path = params->diffusion_model_path;
  sd_params.llm_path = params->llm_path;
  sd_params.llm_vision_path = params->llm_vision_path;
  sd_params.vae_path = params->vae_path;
  sd_params.n_threads = params->n_threads > 0 ? params->n_threads : 4;
  sd_params.flash_attn = params->flash_attn;
  sd_params.diffusion_flash_attn = params->flash_attn;
  sd_params.vae_conv_direct = params->vae_conv_direct;
  sd_params.disable_prefetch = false;

  std::string effective_backend =
      (params->backend && params->backend[0]) ? params->backend : "diffusion=HTP0,te=HTP0,vae=HTP0";
  if (const char *env_be = std::getenv("LOCALDREAM_DIT_BACKEND"); env_be && env_be[0]) {
    effective_backend = env_be;
  }

  std::string effective_params_backend =
      (params->params_backend && params->params_backend[0]) ? params->params_backend : "";
  if (const char *env_pb = std::getenv("LOCALDREAM_DIT_PARAMS_BACKEND"); env_pb && env_pb[0]) {
    effective_params_backend = env_pb;
  }

  std::string effective_max_vram;
  if (const char *env_vram = std::getenv("LOCALDREAM_DIT_MAX_VRAM"); env_vram && env_vram[0]) {
    effective_max_vram = env_vram;
  }

  HtpAutoConfig auto_cfg;
  const bool have_htp = htp_auto_configure(params, effective_backend, &auto_cfg);
  if (have_htp && auto_cfg.has_info) {
    if (effective_max_vram.empty() && !auto_cfg.max_vram.empty()) {
      effective_max_vram = auto_cfg.max_vram;
    }
    if (auto_cfg.params_disk && effective_params_backend != "all=disk") {
      effective_params_backend = "all=disk";
    }

    const uint32_t caps = auto_cfg.info.hmx_caps;
    const bool i8only = (caps & GGML_HEXAGON_HMX_CAP_I8ONLY) != 0;
    const bool no_hmx = (auto_cfg.info.n_hmx == 0);
    const bool qwen_v73_4mb =
        (params->kind == DIT_MODEL_QWEN_IMAGE_2_1 && auto_cfg.info.arch > 0 &&
         auto_cfg.info.arch <= 73 && auto_cfg.info.vtcm_size > 0 &&
         auto_cfg.info.vtcm_size <= 4 * kMiB);
    // WanVAE / F16 direct conv requires FP16 HMX and fails/corrupts on v73 4 MB VTCM / INT8-only HMX.
    if (i8only || no_hmx || qwen_v73_4mb) {
      effective_backend = rewrite_vae_backend_to_cpu(effective_backend);
      sd_params.vae_conv_direct = false;
    }

    const char *convrot_str =
        (caps & GGML_HEXAGON_HMX_CAP_CONVROT_CPU)
            ? "cpu"
            : (caps & GGML_HEXAGON_HMX_CAP_CONVROT_W8A8) ? "w4-via-w8a8" : "w4a8-native";
    char msg[512];
    std::snprintf(
        msg, sizeof(msg),
        "DitEngine: HTP v%d vtcm=%lluMiB vmem=%zuMiB hvx=%u hmx=%u caps=0x%x "
        "(fp16=%d w8a8=%d w4a8=%d i8only=%d convrot=%s) -> backend=%s params=%s max_vram=%s "
        "vae_conv_direct=%d\n",
        auto_cfg.info.arch,
        static_cast<unsigned long long>(auto_cfg.info.vtcm_size / kMiB),
        auto_cfg.info.max_vmem / kMiB, auto_cfg.info.n_hvx, auto_cfg.info.n_hmx, caps,
        (caps & GGML_HEXAGON_HMX_CAP_FP16_OK) ? 1 : 0,
        (caps & GGML_HEXAGON_HMX_CAP_W8A8_OK) ? 1 : 0,
        (caps & GGML_HEXAGON_HMX_CAP_W4A8_OK) ? 1 : 0, i8only ? 1 : 0, convrot_str,
        effective_backend.c_str(),
        effective_params_backend.empty() ? "<default>" : effective_params_backend.c_str(),
        effective_max_vram.empty() ? "<auto>" : effective_max_vram.c_str(),
        sd_params.vae_conv_direct ? 1 : 0);
    forward_log(SD_LOG_INFO, msg, nullptr);
  }

  if (vae_backend_is_cpu(effective_backend)) {
    sd_params.vae_conv_direct = false;
  }
  if (!effective_backend.empty()) sd_params.backend = effective_backend.c_str();
  if (!effective_params_backend.empty())
    sd_params.params_backend = effective_params_backend.c_str();
  if (!effective_max_vram.empty()) sd_params.max_vram = effective_max_vram.c_str();

  auto *ctx = new dit_ctx();
  ctx->kind = params->kind;
  ctx->htp_dev_name = diffusion_device_name(effective_backend.c_str());
  if (const char *user_limit = user_htp_compute_limit()) {
    ctx->compute_limit_mib = std::max(0, std::atoi(user_limit));
  } else if (auto_cfg.has_info && auto_cfg.info.arch > 0 && auto_cfg.info.arch < 75 &&
             params->kind != DIT_MODEL_QWEN_IMAGE_2_1) {
    ctx->compute_limit_mib = kHtpV73ComputeLimitMiB;
  }
  ctx->sd = new_sd_ctx(&sd_params);
  if (!ctx->sd) {
    g_create_error = "new_sd_ctx failed";
    delete ctx;
    return nullptr;
  }
  return ctx;
}

void engine_destroy(dit_ctx *ctx) {
  if (!ctx) return;
  if (ctx->sd) free_sd_ctx(ctx->sd);
  delete ctx;
}

bool engine_generate(dit_ctx *ctx, const dit_gen_params *params, dit_progress_cb progress,
                     dit_preview_cb preview, void *user_data, uint8_t **out_pixels,
                     int *out_width, int *out_height, int *out_channels) {
  if (!ctx || !ctx->sd || !params || !out_pixels || !out_channels) return false;
  ctx->last_error.clear();

  std::lock_guard<std::mutex> lock(g_gen_mutex);

  if (ctx->htp_lost) {
    ctx->last_error = kHtpSessionLostMsg;
    return false;
  }

  ctx->compute_limit_hit = false;
  setenv("LOCALDREAM_HTP_MAX_COMPUTE_MIB", std::to_string(ctx->compute_limit_mib).c_str(), 1);

  sd_img_gen_params_t gen;
  sd_img_gen_params_init(&gen);
  gen.prompt = params->prompt ? params->prompt : "";
  gen.negative_prompt = params->negative_prompt ? params->negative_prompt : "";
  gen.width = params->width;
  gen.height = params->height;
  gen.seed = params->seed;
  gen.batch_count = 1;
  gen.sample_params.sample_steps = params->steps;
  gen.sample_params.guidance.txt_cfg = params->cfg_scale;
  gen.sample_params.guidance.distilled_guidance = params->guidance;
  if (params->sample_method && params->sample_method[0])
    gen.sample_params.sample_method = str_to_sample_method(params->sample_method);

  if (params->init_image_rgb && params->init_width > 0 && params->init_height > 0) {
    gen.init_image.width = static_cast<uint32_t>(params->init_width);
    gen.init_image.height = static_cast<uint32_t>(params->init_height);
    gen.init_image.channel = 3;
    gen.init_image.data = const_cast<uint8_t *>(params->init_image_rgb);
    gen.strength = params->denoise_strength;
  }

  if (params->mask_image && params->mask_width > 0 && params->mask_height > 0) {
    if (!gen.init_image.data) {
      ctx->last_error = "inpaint mask requires an init image";
      return false;
    }
    if (params->mask_width != params->init_width ||
        params->mask_height != params->init_height) {
      ctx->last_error = "inpaint mask dimensions do not match init image";
      return false;
    }
    gen.mask_image.width = static_cast<uint32_t>(params->mask_width);
    gen.mask_image.height = static_cast<uint32_t>(params->mask_height);
    gen.mask_image.channel = 1;
    gen.mask_image.data = const_cast<uint8_t *>(params->mask_image);
  }

  std::vector<sd_image_t> reference_images;
  if (params->reference_image_count > 0) {
    if (!params->reference_images_rgb ||
        !params->reference_widths || !params->reference_heights) {
      ctx->last_error = "invalid reference images";
      return false;
    }
    reference_images.reserve(params->reference_image_count);
    for (int i = 0; i < params->reference_image_count; ++i) {
      if (!params->reference_images_rgb[i] || params->reference_widths[i] <= 0 ||
          params->reference_heights[i] <= 0) {
        ctx->last_error = "invalid reference image";
        return false;
      }
      reference_images.push_back(
          {static_cast<uint32_t>(params->reference_widths[i]),
           static_cast<uint32_t>(params->reference_heights[i]), 3,
           const_cast<uint8_t *>(params->reference_images_rgb[i])});
    }
    gen.ref_images = reference_images.data();
    gen.ref_images_count = static_cast<int>(reference_images.size());
    gen.ref_image_args =
        ctx->kind == DIT_MODEL_QWEN_IMAGE_2_1
            ? "preset=qwen"
            : ctx->kind == DIT_MODEL_KREA_2_TURBO
                  ? "preset=krea2_ostris_edit"
                  : "preset=flux2";
  }

  if (params->vae_tile_size > 0) {
    gen.vae_tiling_params.enabled = true;
    gen.vae_tiling_params.tile_size_x = params->vae_tile_size;
    gen.vae_tiling_params.tile_size_y = params->vae_tile_size;
    gen.vae_tiling_params.target_overlap = params->vae_tile_overlap;
  }

  int sampling_steps = std::max(1, params->steps);
  if (gen.init_image.data && gen.strength < 1.0f) {
    // stable-diffusion.cpp retains t_enc + 1 intervals after trimming.
    const int t_enc = static_cast<int>(params->steps * gen.strength);
    sampling_steps = std::clamp(t_enc + 1, 1, std::max(1, params->steps));
  }
  g_active = ActiveGeneration{progress, preview, user_data, ctx, false, false,
                              sampling_steps};
  sd_set_progress_callback(progress ? forward_progress : nullptr, nullptr);
  if (preview && ctx->preview_interval > 0) {
    sd_set_preview_callback(forward_preview, PREVIEW_PROJ, ctx->preview_interval,
                            /*denoised=*/true, /*noisy=*/false, nullptr);
  } else {
    sd_set_preview_callback(nullptr, PREVIEW_NONE, 0, false, false, nullptr);
  }

  sd_image_t *images = nullptr;
  int image_count = 0;
  const bool ok = generate_image(ctx->sd, &gen, &images, &image_count);

  sd_set_progress_callback(nullptr, nullptr);
  sd_set_preview_callback(nullptr, PREVIEW_NONE, 0, false, false, nullptr);
  const bool cancelled = g_active.cancelled;
  g_active = ActiveGeneration{};
  // Clear the sticky cancel flag so the context stays usable afterwards.
  if (cancelled) sd_cancel_generation(ctx->sd, SD_CANCEL_RESET);

  if (!ok || image_count < 1 || !images || !images[0].data) {
    ctx->last_error = cancelled ? "cancelled" : "generate_image failed";
    if (!cancelled && htp_session_lost(ctx->htp_dev_name)) {
      ctx->htp_lost = true;
      ctx->last_error = kHtpSessionLostMsg;
    } else if (!cancelled && ctx->compute_limit_hit) {
      ctx->last_error =
          "htp_compute_limit: this resolution and prompt length need a larger compute buffer than "
          "this device can run reliably (limit " +
          std::to_string(ctx->compute_limit_mib) +
          " MiB). Use a smaller resolution or a shorter prompt.";
    }
    if (images) free_sd_images(images, std::max(0, image_count));
    return false;
  }

  sd_image_t &image = images[0];
  size_t pixel_count = 0;
  if (!image_pixel_count(image, &pixel_count) ||
      (image.channel != 3 && image.channel != 4)) {
    ctx->last_error = "unsupported generated image dimensions/channels: " +
                      std::to_string(image.width) + "x" +
                      std::to_string(image.height) + "x" +
                      std::to_string(image.channel);
    free_sd_images(images, image_count);
    return false;
  }

  std::string content_err;
  if (!validate_output_image(image, pixel_count, &content_err)) {
    ctx->last_error = content_err;
    free_sd_images(images, image_count);
    return false;
  }

  // Transfer the original interleaved allocation. In particular, preserve
  // Qwen Image 2.1's native alpha channel for the core/Kotlin receiver.
  *out_pixels = image.data;
  *out_channels = static_cast<int>(image.channel);
  image.data = nullptr;
  if (out_width) *out_width = static_cast<int>(image.width);
  if (out_height) *out_height = static_cast<int>(image.height);
  free_sd_images(images, image_count);
  return true;
}

void engine_free_image(uint8_t *pixels) { free(pixels); }

const char *engine_last_error(const dit_ctx *ctx) {
  if (!ctx) return g_create_error.c_str();
  return ctx->last_error.c_str();
}

void engine_set_log_callback(dit_log_cb cb, void *user_data) {
  g_log_cb = cb;
  g_log_user_data = user_data;
  sd_set_log_callback(cb ? forward_log : nullptr, nullptr);
}

void engine_set_preview_interval(dit_ctx *ctx, int interval) {
  if (ctx) ctx->preview_interval = interval;
}

const dit_engine_api g_api = {
    DIT_ENGINE_ABI_VERSION,
    engine_create,
    engine_destroy,
    engine_generate,
    engine_free_image,
    engine_last_error,
    engine_set_log_callback,
    engine_set_preview_interval,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const dit_engine_api *dit_engine_get_api(
    int requested_abi_version) {
  if (requested_abi_version != DIT_ENGINE_ABI_VERSION) return nullptr;
  return &g_api;
}
