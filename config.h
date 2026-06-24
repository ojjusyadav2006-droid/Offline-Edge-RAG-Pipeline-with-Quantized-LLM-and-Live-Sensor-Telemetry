#pragma once

// ─── llama.cpp / model ─────────────────────────────────────────────────────
#define MODEL_PATH          "models/phi-3-mini-4k-instruct-q4_0.gguf"
#define N_CTX               4096          // context window tokens
#define N_THREADS           4             // CPU threads for inference
#define N_GPU_LAYERS        0             // 0 = pure CPU (edge device)
#define MAX_TOKENS_REPLY    256
#define TEMPERATURE         0.2f

// ─── FAISS vector index ─────────────────────────────────────────────────────
#define EMBED_DIM           384           // MiniLM-L6 output dimension
#define FAISS_NLIST         64            // IVF cluster count
#define FAISS_NPROBE        8             // clusters to search at query time
#define TOP_K_RESULTS       4

// ─── Sensor ingestion ───────────────────────────────────────────────────────
#define SPI_DEVICE          "/dev/spidev0.0"
#define I2C_DEVICE          "/dev/i2c-1"
#define SENSOR_BUF_LEN      64            // bytes per SPI/I2C read
#define EMBED_SENSOR_DIM    16            // projected sensor embedding dim
#define SENSOR_POLL_HZ      10            // sensor polling frequency

// ─── Inference latency budget ───────────────────────────────────────────────
#define MAX_INFERENCE_MS    1800          // 1.8 s hard budget
