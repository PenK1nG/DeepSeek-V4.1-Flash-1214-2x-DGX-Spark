# Build custom sm_121a CUDA/C++ kernels & io_uring UMA reader for DeepSeek-V4.1-Flash-1214 (2x DGX Spark)

CXX      ?= g++
CUDA_DIR ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda; elif [ -x /usr/local/cuda-13.0/bin/nvcc ]; then echo /usr/local/cuda-13.0; else dirname $$(dirname $$(which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)); fi)
NVCC     ?= $(CUDA_DIR)/bin/nvcc
CUDA_ARCH ?= sm_121a

UNAME_S  := $(shell uname -s)
UNAME_M  := $(shell uname -m)
BUILD_DIR := build
CXXFLAGS  := -O3 -std=c++17 -fPIC -Wall -Wextra -pthread
LDFLAGS   := -pthread -ldl

# Enable ARMv8+ hardware CRC32C instructions on Grace/aarch64 Linux when supported
ifeq ($(UNAME_S),Linux)
ifeq ($(UNAME_M),aarch64)
HAS_ARM_CRC := $(shell $(CXX) -march=armv8-a+crc -dM -E - </dev/null 2>/dev/null | grep -q __ARM_FEATURE_CRC32 && echo 1 || echo 0)
ifeq ($(HAS_ARM_CRC),1)
    CXXFLAGS += -march=armv8-a+crc
endif
endif
endif

# Auto-detect liburing; zero-dependency raw Linux io_uring syscalls are used automatically when absent.
ifeq ($(UNAME_S),Linux)
HAS_LIBURING := $(shell printf '\043include <liburing.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -luring -o /dev/null 2>/dev/null && echo 1 || echo 0)
else
HAS_LIBURING := 0
endif
ifeq ($(HAS_LIBURING),1)
    URING_FLAGS := -DDS41_HAVE_LIBURING=1
    URING_LIBS  := -luring
else
    URING_FLAGS := -DDS41_HAVE_LIBURING=0
    URING_LIBS  :=
endif

NVCCFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) --use_fast_math -Xcompiler -fPIC,-Wall

.PHONY: all clean io-only info viterbi libe8m0_lut_unpack.so liburing_expert_io.so libkv_nvme_store.so libengram_lru_cache.so libfused_hadamard_mxfp8.so libexpert_budget.so

all: $(BUILD_DIR)/libe8m0_lut_unpack.so $(BUILD_DIR)/liburing_expert_io.so $(BUILD_DIR)/libkv_nvme_store.so $(BUILD_DIR)/libengram_lru_cache.so $(BUILD_DIR)/libfused_hadamard_mxfp8.so $(BUILD_DIR)/libexpert_budget.so $(BUILD_DIR)/bench_kernels $(BUILD_DIR)/bench_trellismx_fusion

io-only: $(BUILD_DIR)/liburing_expert_io.so $(BUILD_DIR)/libkv_nvme_store.so $(BUILD_DIR)/libengram_lru_cache.so
libe8m0_lut_unpack.so: $(BUILD_DIR)/libe8m0_lut_unpack.so
liburing_expert_io.so: $(BUILD_DIR)/liburing_expert_io.so
libkv_nvme_store.so: $(BUILD_DIR)/libkv_nvme_store.so
libengram_lru_cache.so: $(BUILD_DIR)/libengram_lru_cache.so
libfused_hadamard_mxfp8.so: $(BUILD_DIR)/libfused_hadamard_mxfp8.so
libexpert_budget.so: $(BUILD_DIR)/libexpert_budget.so
viterbi: $(BUILD_DIR)/libtrellismx_viterbi.so

info:
	@echo "CXX=$(CXX) NVCC=$(NVCC) CUDA_ARCH=$(CUDA_ARCH) HAS_LIBURING=$(HAS_LIBURING) HAS_ARM_CRC=$(HAS_ARM_CRC)"

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libe8m0_lut_unpack.so: e8m0_lut_unpack.cu e8m0_lut_unpack.h ds41epk2_format.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --shared e8m0_lut_unpack.cu -o $@

$(BUILD_DIR)/liburing_expert_io.so: uring_expert_io.cpp uring_expert_io.h ds41epk2_format.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(URING_FLAGS) -shared uring_expert_io.cpp -o $@ $(LDFLAGS) $(URING_LIBS)

$(BUILD_DIR)/libkv_nvme_store.so: kv_nvme_store.cpp kv_nvme_store.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(URING_FLAGS) -shared kv_nvme_store.cpp -o $@ $(LDFLAGS) $(URING_LIBS)

$(BUILD_DIR)/libengram_lru_cache.so: engram_lru_cache.cpp engram_lru_cache.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared engram_lru_cache.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/uring_expert_io.o: uring_expert_io.cpp uring_expert_io.h ds41epk2_format.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(URING_FLAGS) -c uring_expert_io.cpp -o $@

$(BUILD_DIR)/e8m0_lut_unpack.o: e8m0_lut_unpack.cu e8m0_lut_unpack.h ds41epk2_format.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c e8m0_lut_unpack.cu -o $@

$(BUILD_DIR)/bench_kernels: bench_kernels.cu $(BUILD_DIR)/e8m0_lut_unpack.o $(BUILD_DIR)/uring_expert_io.o ds41epk2_format.h e8m0_lut_unpack.h uring_expert_io.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) bench_kernels.cu $(BUILD_DIR)/e8m0_lut_unpack.o $(BUILD_DIR)/uring_expert_io.o -o $@ -Xcompiler -pthread -Xlinker -export-dynamic -ldl $(URING_LIBS)

$(BUILD_DIR)/libfused_hadamard_mxfp8.so: fused_hadamard_mxfp8.cu fused_hadamard_mxfp8.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --shared fused_hadamard_mxfp8.cu -o $@

$(BUILD_DIR)/libexpert_budget.so: expert_budget_kernel.cu expert_budget_kernel.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -Wextra --shared expert_budget_kernel.cu -o $@

$(BUILD_DIR)/fused_hadamard_mxfp8.o: fused_hadamard_mxfp8.cu fused_hadamard_mxfp8.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c fused_hadamard_mxfp8.cu -o $@

$(BUILD_DIR)/bench_trellismx_fusion: bench_trellismx_fusion.cu $(BUILD_DIR)/fused_hadamard_mxfp8.o fused_hadamard_mxfp8.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) bench_trellismx_fusion.cu $(BUILD_DIR)/fused_hadamard_mxfp8.o -o $@

$(BUILD_DIR)/libtrellismx_viterbi.so: trellismx_viterbi.cu trellismx_viterbi.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --shared trellismx_viterbi.cu -o $@

clean:
	rm -rf $(BUILD_DIR)
