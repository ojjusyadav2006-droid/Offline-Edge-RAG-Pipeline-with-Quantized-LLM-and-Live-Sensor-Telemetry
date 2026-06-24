cmake_minimum_required(VERSION 3.16)
project(EdgeRAG CXX)
set(CMAKE_CXX_STANDARD 17)

# ─── Build type ─────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-O3 -march=native -Wall -Wextra)

# ─── Include dirs ───────────────────────────────────────────────────────────
include_directories(include)

# ─── Optional: llama.cpp ────────────────────────────────────────────────────
# Set LLAMA_DIR to your llama.cpp checkout root, e.g.:
#   cmake -DLLAMA_DIR=/opt/llama.cpp ..
if(DEFINED LLAMA_DIR)
    include_directories(${LLAMA_DIR})
    link_directories(${LLAMA_DIR}/build/src)
    add_definitions(-DHAVE_LLAMA)
    set(LLAMA_LIBS llama)
    message(STATUS "llama.cpp enabled: ${LLAMA_DIR}")
else()
    message(STATUS "llama.cpp not set – building in stub mode (HAVE_LLAMA not defined)")
    set(LLAMA_LIBS "")
endif()

# ─── Optional: FAISS ────────────────────────────────────────────────────────
# Set FAISS_DIR to your FAISS build root, e.g.:
#   cmake -DFAISS_DIR=/opt/faiss ..
if(DEFINED FAISS_DIR)
    include_directories(${FAISS_DIR})
    link_directories(${FAISS_DIR}/build/faiss)
    add_definitions(-DHAVE_FAISS)
    set(FAISS_LIBS faiss)
    message(STATUS "FAISS enabled: ${FAISS_DIR}")
else()
    message(STATUS "FAISS not set – building in stub mode (HAVE_FAISS not defined)")
    set(FAISS_LIBS "")
endif()

# ─── Executable ─────────────────────────────────────────────────────────────
add_executable(edge_rag
    src/edge_rag_pipeline.cpp
)

target_link_libraries(edge_rag
    ${LLAMA_LIBS}
    ${FAISS_LIBS}
    pthread
)

# ─── Install ────────────────────────────────────────────────────────────────
install(TARGETS edge_rag DESTINATION bin)
