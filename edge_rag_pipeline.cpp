/**
 * edge_rag_pipeline.cpp
 * ----------------------
 * Offline Edge-RAG orchestrator.
 *
 * Pipeline:
 *   1. SensorIngestionPipeline → raw sensor frames → EmbeddingMatrix
 *   2. SensorVectorIndex       → store / anomaly-detect live telemetry
 *   3. TextVectorIndex         → search document corpus for relevant chunks
 *   4. LLMEngine               → assemble RAG prompt → generate answer
 *
 * All computation is local; zero network calls.
 *
 * Build (example – adjust paths to your llama.cpp and FAISS installs):
 *
 *   g++ -O3 -march=native -std=c++17 \
 *       -DHAVE_FAISS -DHAVE_LLAMA \
 *       -I./include \
 *       -I/path/to/llama.cpp \
 *       -I/path/to/faiss \
 *       src/edge_rag_pipeline.cpp \
 *       -L/path/to/llama.cpp/build -lllama \
 *       -L/path/to/faiss/build/faiss -lfaiss \
 *       -lpthread -o edge_rag
 *
 * Without external libs (stub mode for review / CI):
 *   g++ -O2 -std=c++17 -I./include src/edge_rag_pipeline.cpp -o edge_rag
 */

#include <iostream>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <chrono>

#include "config.h"
#include "sensor_ingestion.h"
#include "vector_index.h"
#include "llm_engine.h"

// ─── Tiny helpers ───────────────────────────────────────────────────────────

/** Convert an EmbeddingMatrix row back to a float* for FAISS query. */
static const float* row(const std::vector<float>& mat, int i, int dim) {
    return mat.data() + i * dim;
}

/**
 * Build a one-line natural-language summary of the most recent sensor frame.
 * Used to inject live context into the LLM prompt.
 */
static std::string summarise_sensor(const EmbeddingMatrix& mat) {
    // Use last row as proxy for "most recent frame"
    int n = (int)(mat.size() / EMBED_SENSOR_DIM);
    if (n == 0) return "no sensor data";

    // We only have the embedding, not the raw frame here – in a real system
    // you'd keep a ring buffer of SensorFrame.  For the demo we report stats
    // on the embedding vector itself (mean, max activation).
    const float* v = row(mat, n - 1, EMBED_SENSOR_DIM);
    float mean = 0.0f, mx = -1e9f;
    for (int d = 0; d < EMBED_SENSOR_DIM; ++d) {
        mean += v[d];
        if (v[d] > mx) mx = v[d];
    }
    mean /= EMBED_SENSOR_DIM;

    std::ostringstream ss;
    ss << "embedding mean=" << mean << " max=" << mx
       << " (frame " << n << ")";
    return ss.str();
}

// ─── Demo corpus (replace with real document chunks + precomputed embeddings)

struct DemoDoc { std::string text; std::vector<float> embedding; };

static std::vector<DemoDoc> build_demo_corpus() {
    // 8 fake chunks with EMBED_DIM-dimensional zero-ish embeddings.
    // In production: load chunk texts + their MiniLM-L6 embeddings from disk.
    std::vector<DemoDoc> corpus = {
        {"Phi-3-mini uses grouped-query attention to reduce KV-cache size.",           {}},
        {"4-bit Q4_0 quantization halves model memory vs Q8_0.",                       {}},
        {"llama.cpp applies NEON SIMD intrinsics for ARM Cortex-A55 acceleration.",   {}},
        {"FAISS IVF+PQ achieves near-linear memory scaling with corpus size.",          {}},
        {"SPI operates at up to 50 MHz; I2C is limited to 3.4 MHz in high-speed mode.",{}},
        {"BME280 delivers 0.01 °C temperature resolution via 20-bit ADC.",             {}},
        {"Edge AI inference latency is dominated by memory bandwidth, not FLOPs.",     {}},
        {"RAG grounds LLM outputs in retrieved facts, reducing hallucination rate.",   {}},
    };

    // Assign deterministic pseudo-embeddings (unit vectors along each axis)
    for (size_t i = 0; i < corpus.size(); ++i) {
        corpus[i].embedding.assign(EMBED_DIM, 0.0f);
        // Spread chunks across the embedding space
        for (int d = 0; d < EMBED_DIM; ++d)
            corpus[i].embedding[d] = (d % (int)(corpus.size()) == (int)i) ? 1.0f : 0.0f;
    }
    return corpus;
}

// ─── EdgeRAGPipeline ────────────────────────────────────────────────────────

class EdgeRAGPipeline {
public:
    EdgeRAGPipeline() {
        std::cout << "[EdgeRAG] Initialising pipeline...\n";

        // 1. Load LLM
        std::cout << "[EdgeRAG] Loading Phi-3-mini (" << MODEL_PATH << ")...\n";
        llm_.load();
        std::cout << "[EdgeRAG] Model loaded.\n";

        // 2. Build / load text index
        build_text_index();

        std::cout << "[EdgeRAG] Pipeline ready. Latency budget: "
                  << MAX_INFERENCE_MS << " ms\n";
    }

    /**
     * Main query entry point.
     *
     * @param user_query   natural-language question from the operator
     * @param n_sensor_frames  how many live sensor frames to ingest
     */
    void query(const std::string& user_query, int n_sensor_frames = 10) {
        auto wall_start = std::chrono::steady_clock::now();

        // ── Step 1: Ingest live sensor data ─────────────────────────────────
        std::cout << "[EdgeRAG] Collecting " << n_sensor_frames
                  << " sensor frames...\n";
        EmbeddingMatrix sensor_mat = ingestion_.collect(n_sensor_frames);
        sensor_index_.add(sensor_mat);
        std::string sensor_summary = summarise_sensor(sensor_mat);
        std::cout << "[EdgeRAG] Sensor: " << sensor_summary << "\n";

        // ── Step 2: Embed the query (stub: use first row of sensor mat as proxy)
        // In production: run the same MiniLM-L6 model used to build the index.
        std::vector<float> query_emb(EMBED_DIM, 0.0f);
        // Hash the query string into a sparse unit vector for demo routing
        for (char c : user_query)
            query_emb[static_cast<unsigned char>(c) % EMBED_DIM] += 1.0f;
        float norm = 0.0f;
        for (float v : query_emb) norm += v * v;
        norm = std::sqrt(norm);
        if (norm > 1e-6f) for (float& v : query_emb) v /= norm;

        // ── Step 3: Retrieve relevant chunks from text index ─────────────────
        auto hits = text_index_.search(query_emb.data());
        std::vector<std::string> chunks;
        chunks.reserve(hits.size());
        for (auto& h : hits) {
            chunks.push_back(h.chunk_text);
            std::cout << "[EdgeRAG] Retrieved (dist=" << h.distance
                      << "): " << h.chunk_text.substr(0, 60) << "...\n";
        }

        // ── Step 4: LLM inference ─────────────────────────────────────────────
        std::cout << "[EdgeRAG] Running inference...\n";
        auto result = llm_.generate(user_query, chunks, sensor_summary);

        auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - wall_start).count();

        // ── Output ─────────────────────────────────────────────────────────────
        std::cout << "\n──────────────────────────────────────────\n";
        std::cout << "Answer:\n" << result.text << "\n";
        std::cout << "──────────────────────────────────────────\n";
        std::cout << "LLM latency : " << result.latency_ms << " ms "
                  << (result.within_budget ? "✓" : "✗ BUDGET EXCEEDED") << "\n";
        std::cout << "Total wall  : " << total_ms << " ms\n\n";
    }

private:
    void build_text_index() {
        std::cout << "[EdgeRAG] Building text vector index...\n";
        auto corpus = build_demo_corpus();

        // Flatten embeddings for FAISS
        std::vector<float> flat;
        flat.reserve(corpus.size() * EMBED_DIM);
        std::vector<std::string> texts;
        for (auto& doc : corpus) {
            for (float v : doc.embedding) flat.push_back(v);
            texts.push_back(doc.text);
        }

        // IVF+PQ requires training before adding
        // For a corpus smaller than FAISS_NLIST*39 we fall back to
        // using the corpus itself as training data (overfit is fine here
        // since we're demonstrating structure, not recall).
        //
        // NOTE: with HAVE_FAISS defined and a tiny demo corpus this will
        // throw; swap in a real corpus of ≥2500 chunks for production.
#ifdef HAVE_FAISS
        try {
            text_index_.train(flat.data(), (int64_t)corpus.size());
        } catch (const std::exception& e) {
            std::cerr << "[EdgeRAG] IVF train warning: " << e.what()
                      << " — falling back to stub search\n";
        }
#endif
        text_index_.add(flat.data(), (int64_t)corpus.size(), texts);
        std::cout << "[EdgeRAG] Index contains " << text_index_.size()
                  << " chunks.\n";
    }

    SensorIngestionPipeline ingestion_;
    SensorVectorIndex       sensor_index_;
    TextVectorIndex         text_index_;
    LLMEngine               llm_;
};

// ─── main ───────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    try {
        EdgeRAGPipeline pipeline;

        // Interactive loop
        std::string query;
        if (argc > 1) {
            // Single-shot mode: pass query as CLI arg
            for (int i = 1; i < argc; ++i) {
                query += argv[i];
                if (i < argc - 1) query += " ";
            }
            pipeline.query(query);
        } else {
            std::cout << "EdgeRAG REPL (Ctrl-D to exit)\n> ";
            while (std::getline(std::cin, query)) {
                if (!query.empty()) pipeline.query(query);
                std::cout << "> ";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[EdgeRAG] Fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
