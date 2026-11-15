// Standalone sanity test: real whisper.h + dlopen of bundled dylib (mirrors NIRWhisper in the plugin).
#include "whisper.h"
#include <dlfcn.h>
#include <cstdio>
#include <vector>
#include <cstdint>
int main(int argc, char** argv) {
    void* h = dlopen(argv[1], RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
    auto ctxdef = (whisper_context_params(*)())dlsym(h, "whisper_context_default_params");
    auto fulldef = (whisper_full_params(*)(whisper_sampling_strategy))dlsym(h, "whisper_full_default_params");
    auto init = (whisper_context*(*)(const char*, whisper_context_params))dlsym(h, "whisper_init_from_file_with_params");
    auto full = (int(*)(whisper_context*, whisper_full_params, const float*, int))dlsym(h, "whisper_full");
    auto nseg = (int(*)(whisper_context*))dlsym(h, "whisper_full_n_segments");
    auto txt = (const char*(*)(whisper_context*, int))dlsym(h, "whisper_full_get_segment_text");
    auto cp = ctxdef(); cp.use_gpu = false;
    auto* ctx = init(argv[2], cp);
    if (!ctx) { printf("init failed\n"); return 2; }
    FILE* f = fopen(argv[3], "rb"); fseek(f, 44, SEEK_SET);
    std::vector<int16_t> pcm(16000 * 30); size_t n = fread(pcm.data(), 2, pcm.size(), f); pcm.resize(n);
    std::vector<float> fl(n); for (size_t i = 0; i < n; i++) fl[i] = pcm[i] / 32768.f;
    auto p = fulldef(WHISPER_SAMPLING_GREEDY);
    p.language = argc > 4 ? argv[4] : "auto"; p.detect_language = false; p.n_threads = 4; p.print_progress = false; p.print_realtime = false; p.print_timestamps = false; p.print_special = false;
    int r = full(ctx, p, fl.data(), (int)fl.size());
    printf("full=%d segs=%d\n", r, nseg(ctx));
    for (int i = 0; i < nseg(ctx); i++) printf("TEXT: %s\n", txt(ctx, i));
    return 0;
}
