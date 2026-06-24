/**
 * llm_engine.h
 * ------------
 * Thin wrapper around llama.cpp for 4-bit quantized Phi-3-mini inference.
 *
 * Targets sub-1800 ms end-to-end latency on a Cortex-A55 class CPU with
 * N_THREADS physical cores.  Phi-3-mini-4k Q4_0 at ~2.2 GB fits comfortably
 * in 4 GB LPDDR4 with headroom for FAISS index + OS.
 *
 * Key latency levers:
 *   - Q4_0 quantization:  weights stored as int4, dequantised on-the-fly
 *   - mmap model file:    avoids loading entire model into RAM at init
 *   - kv-cache:           allocated once, reused across calls
 *   - batch decode:       context + retrieved chunks tokenised in one pass
 *
 * Dependencies: llama.cpp (build with LLAMA_NATIVE=on for NEON/AVX)
 *               #include "llama.h" from llama.cpp root
 */

#pragma once
#include <string>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <sstream>
#include <cstring>
#include <iostream>

// llama.cpp public C API
#ifdef HAVE_LLAMA
#  include "llama.h"
#endif

#include "config.h"

// ---------------------------------------------------------------------------
// InferenceResult
// ---------------------------------------------------------------------------
struct InferenceResult {
    std::string text;          // generated answer
    int64_t     latency_ms;    // wall-clock inference time
    bool        within_budget; // latency_ms < MAX_INFERENCE_MS
};

// ---------------------------------------------------------------------------
// LLMEngine – manages model lifecycle + inference
// ---------------------------------------------------------------------------
class LLMEngine {
public:
    LLMEngine() = default;
    ~LLMEngine() { unload(); }

    // Non-copyable (owns a C resource handle)
    LLMEngine(const LLMEngine&)            = delete;
    LLMEngine& operator=(const LLMEngine&) = delete;

    /**
     * Load the GGUF model from disk.
     * Uses llama_model_params to mmap the file so only touched pages are
     * resident in RAM – critical for edge devices.
     */
    void load(const std::string& model_path = MODEL_PATH) {
#ifdef HAVE_LLAMA
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = N_GPU_LAYERS;  // 0 → pure CPU
        mparams.use_mmap     = true;           // mmap: load on demand

        model_ = llama_load_model_from_file(model_path.c_str(), mparams);
        if (!model_)
            throw std::runtime_error("LLMEngine: failed to load " + model_path);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = N_CTX;
        cparams.n_threads = N_THREADS;
        cparams.n_batch   = 512;

        ctx_ = llama_new_context_with_model(model_, cparams);
        if (!ctx_)
            throw std::runtime_error("LLMEngine: failed to create context");

        vocab_ = llama_model_get_vocab(model_);
#else
        model_path_ = model_path;
        loaded_stub_ = true;
#endif
    }

    void unload() {
#ifdef HAVE_LLAMA
        if (ctx_)   { llama_free(ctx_);         ctx_   = nullptr; }
        if (model_) { llama_free_model(model_);  model_ = nullptr; }
        llama_backend_free();
#endif
        loaded_stub_ = false;
    }

    /**
     * Run RAG inference.
     *
     * Assembles a Phi-3 chat prompt:
     *   <|user|>
     *   Context:
     *   [chunk_1] ... [chunk_k]
     *
     *   Question: {user_query}
     *   <|end|>
     *   <|assistant|>
     *
     * @param user_query   raw question string
     * @param context_chunks  retrieved chunks from TextVectorIndex::search()
     * @param sensor_summary  one-line summary of recent sensor telemetry
     * @return InferenceResult with generated text and timing
     */
    InferenceResult generate(const std::string& user_query,
                             const std::vector<std::string>& context_chunks,
                             const std::string& sensor_summary = "") {
        std::string prompt = build_prompt(user_query, context_chunks, sensor_summary);

        auto t0 = std::chrono::steady_clock::now();

#ifdef HAVE_LLAMA
        // ── Tokenise ───────────────────────────────────────────────────────
        std::vector<llama_token> tokens(prompt.size() + 64);
        int n_tok = llama_tokenize(vocab_, prompt.c_str(), (int)prompt.size(),
                                   tokens.data(), (int)tokens.size(),
                                   /*add_special=*/true, /*parse_special=*/true);
        if (n_tok < 0)
            throw std::runtime_error("LLMEngine: tokenisation failed");
        tokens.resize(n_tok);

        // ── Decode prompt (prefill) ────────────────────────────────────────
        llama_kv_cache_clear(ctx_);
        llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
        if (llama_decode(ctx_, batch) != 0)
            throw std::runtime_error("LLMEngine: prefill decode failed");

        // ── Autoregressive generation (decode) ────────────────────────────
        std::string output;
        int n_gen = 0;

        while (n_gen < MAX_TOKENS_REPLY) {
            // Check budget mid-generation
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= MAX_INFERENCE_MS) break;

            // Sample next token
            auto* logits = llama_get_logits_ith(ctx_, -1);
            int n_vocab  = llama_vocab_n_tokens(vocab_);

            llama_token_data_array candidates;
            std::vector<llama_token_data> cdata(n_vocab);
            for (int i = 0; i < n_vocab; ++i)
                cdata[i] = {i, logits[i], 0.0f};
            candidates = {cdata.data(), (size_t)n_vocab, false};

            llama_sampler* sampler = llama_sampler_chain_init(
                llama_sampler_chain_default_params());
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(TEMPERATURE));
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

            llama_token tok = llama_sampler_sample(sampler, ctx_, -1);
            llama_sampler_free(sampler);

            if (llama_vocab_is_eog(vocab_, tok)) break;

            char buf[256] = {};
            llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, false);
            output += buf;
            ++n_gen;

            llama_batch next = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx_, next) != 0) break;
        }

        auto t1 = std::chrono::steady_clock::now();
        int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        return {output, ms, ms < MAX_INFERENCE_MS};

#else
        // ── Stub (no llama.cpp) ───────────────────────────────────────────
        std::string stub = "[LLM stub – llama.cpp not linked]\n"
                           "Query: " + user_query + "\n"
                           "Chunks: " + std::to_string(context_chunks.size());
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        return {stub, ms, true};
#endif
    }

private:
    // ── Build Phi-3 instruct prompt ─────────────────────────────────────────
    static std::string build_prompt(const std::string& query,
                                    const std::vector<std::string>& chunks,
                                    const std::string& sensor_summary) {
        std::ostringstream ss;
        ss << "<|user|>\n";
        if (!sensor_summary.empty())
            ss << "Live sensor state: " << sensor_summary << "\n\n";
        ss << "Context:\n";
        for (size_t i = 0; i < chunks.size(); ++i)
            ss << "[" << (i+1) << "] " << chunks[i] << "\n";
        ss << "\nQuestion: " << query << "\n<|end|>\n<|assistant|>\n";
        return ss.str();
    }

#ifdef HAVE_LLAMA
    llama_model*   model_ = nullptr;
    llama_context* ctx_   = nullptr;
    const llama_vocab* vocab_ = nullptr;
#endif
    std::string model_path_;
    bool        loaded_stub_ = false;
};
