// Copyright (c) 2026 NIR Project. All Rights Reserved.
// Minimal whisper.cpp C-API header for Unreal Engine 5 integration.

#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WHISPER_SAMPLE_RATE 16000
#define WHISPER_N_FFT       400
#define WHISPER_HOP_LENGTH  160
#define WHISPER_CHUNK_SIZE  30

struct whisper_context;
struct whisper_state;

struct whisper_context_params {
    bool   use_gpu;
    bool   flash_attn;
    int    gpu_device;
    bool   dtw_token_timestamps;
    int    dtw_aheads_preset;
    int    dtw_n_top;
    size_t dtw_mem_size;
};

struct whisper_full_params {
    int         strategy;
    int         n_threads;
    int         n_max_text_ctx;
    int         offset_ms;
    int         duration_ms;
    bool        translate;
    bool        no_context;
    bool        no_timestamps;
    bool        single_segment;
    bool        print_special;
    bool        print_progress;
    bool        print_realtime;
    bool        print_timestamps;
    const char* language;
    bool        detect_language;
};

inline whisper_context_params whisper_context_default_params() {
    whisper_context_params p;
    p.use_gpu = false;
    p.flash_attn = false;
    p.gpu_device = 0;
    p.dtw_token_timestamps = false;
    p.dtw_aheads_preset = 0;
    p.dtw_n_top = -1;
    p.dtw_mem_size = 1024 * 1024;
    return p;
}

inline whisper_full_params whisper_full_default_params(int strategy) {
    whisper_full_params p;
    p.strategy = strategy;
    p.n_threads = 4;
    p.n_max_text_ctx = 16384;
    p.offset_ms = 0;
    p.duration_ms = 0;
    p.translate = false;
    p.no_context = true;
    p.no_timestamps = true;
    p.single_segment = true;
    p.print_special = false;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.language = "auto";
    p.detect_language = true;
    return p;
}

struct whisper_context* whisper_init_from_file_with_params(const char* path_model, struct whisper_context_params params);
struct whisper_context* whisper_init_from_buffer_with_params(void* buffer, size_t buffer_size, struct whisper_context_params params);
void whisper_free(struct whisper_context* ctx);

int whisper_full(struct whisper_context* ctx, struct whisper_full_params params, const float* samples, int n_samples);
int whisper_full_n_segments(struct whisper_context* ctx);
const char* whisper_full_get_segment_text(struct whisper_context* ctx, int i_segment);
int whisper_full_lang_id(struct whisper_context* ctx);
const char* whisper_lang_str(int id);

#ifdef __cplusplus
}
#endif
