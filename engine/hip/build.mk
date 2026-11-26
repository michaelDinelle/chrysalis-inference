ROCM   ?= $(CURDIR)/data/rocm
CXX    := $(ROCM)/lib/llvm/bin/clang++
BASE   := -std=c++20 -fPIC -Wno-unused-result -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden -fno-semantic-interposition
NOEX   := -fno-exceptions -fno-rtti -fno-unwind-tables -fno-asynchronous-unwind-tables
HIPF   := --rocm-path=$(ROCM) -x hip -O3 --offload-arch=gfx1100 --offload-compress --offload-compression-level=19 $(addprefix -Xarch_host ,$(NOEX)) $(BASE)
TESTF  := --rocm-path=$(ROCM) -x hip -O3 --offload-arch=gfx1100 $(BASE)
CXXF   := -x c++ -D__HIP_PLATFORM_AMD__ -isystem $(ROCM)/include $(BASE)
H      := engine/hip
G      := engine/gpu
LIBS   := -fuse-ld=lld -L$(ROCM)/lib -lhipblaslt -lamdhip64 -Wl,-rpath,$(ROCM)/lib -Wl,--no-undefined -Wl,--gc-sections -Wl,--icf=safe -Wl,--build-id=none -Wl,-z,pack-relative-relocs -Wl,-Bsymbolic-functions -Wl,--as-needed -Wl,-O2
H27    := $(wildcard engine/*.h $(H)/*.h $(H)/27b/*.h $(G)/27b/*.h)
HFN    := $(wildcard engine/*.h $(H)/*.h $(H)/flash-next/*.h $(G)/flash-next/*.h)
I27    := -I$(H)/27b -I$(H) -I$(G)/27b
IFN    := -I$(H)/flash-next -I$(H) -I$(G)/flash-next -I$(GGML)/ggml/include

build/o/sym.ver:
	@mkdir -p $(@D)
	printf '{ global: chrysalis_*; local: *; };\n' > $@
build/o/vision.hip.o: $(H)/vision.hip $(H)/vision.h $(H)/lt_tune.h engine/os.h
	@mkdir -p $(@D)
	$(CXX) $(HIPF) -I$(H) -c -o $@ $<
build/o/gpu.hip.o: $(H)/gpu.hip $(H)/gpu.h engine/os.h
	@mkdir -p $(@D)
	$(CXX) $(HIPF) -I$(H) -c -o $@ $<

MISC27  := $(H)/27b/relayout.hip $(H)/27b/ops.hip $(H)/gdn.hip
OBJ27_K := build/o27/misc.hip.o build/o27/$(H)/27b/quant.hip.o build/o27/$(H)/27b/attn.hip.o build/o/vision.hip.o build/o/gpu.hip.o
OBJ27   := $(OBJ27_K) build/o27/$(G)/27b/model.cpp.o build/o27/$(G)/27b/load.cpp.o build/o27/$(G)/27b/api.cpp.o

build/o27/misc.hip.o: $(MISC27) $(H27)
	@mkdir -p $(@D)
	printf '#include "%s"\n' $(MISC27) > build/o27/misc.hip
	$(CXX) $(HIPF) -I. $(I27) -c -o $@ build/o27/misc.hip
build/o27/%.hip.o: %.hip $(H27)
	@mkdir -p $(@D)
	$(CXX) $(HIPF) $(I27) -c -o $@ $<
build/o27/$(G)/27b/model.cpp.o: $(G)/27b/model.cpp $(H27)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -O3 -fno-rtti $(I27) -c -o $@ $<
build/o27/$(G)/27b/load.cpp.o: $(G)/27b/load.cpp $(H27)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -O3 $(NOEX) $(I27) -c -o $@ $<
build/o27/%.cpp.o: %.cpp $(H27)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -Os -fno-rtti $(I27) -c -o $@ $<

build/libchrysalis.so: $(OBJ27) build/o/sym.ver
	$(CXX) -shared -s -o $@ $(OBJ27) -Wl,--version-script=build/o/sym.ver $(LIBS)

build/o/gpu_pick.o: $(H)/gpu_pick.hip $(H)/gpu.h
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -Os $(NOEX) -I$(H) -c -o $@ $<
build/gpu: build/o/gpu_pick.o build/o/gpu.hip.o
	@mkdir -p build
	$(CXX) -s -o $@ $^ $(LIBS)

engines: build/gpu

build/test_quant build/test_attn build/test_gdn build/test_vision: build/%: tests/hip/%.hip $(OBJ27_K) $(H27)
	@mkdir -p build
	$(CXX) $(TESTF) $(I27) -o $@ $< -x none $(OBJ27_K) $(LIBS)

MISCFN  := $(H)/flash-next/relayout.hip $(H)/flash-next/ops.hip $(H)/flash-next/ple.hip $(H)/gdn.hip
OBJFN_K := build/ofn/misc.hip.o build/ofn/$(H)/flash-next/quant.hip.o build/ofn/$(H)/flash-next/attn.hip.o build/ofn/$(H)/flash-next/moe.hip.o \
           build/o/vision.hip.o build/o/gpu.hip.o build/ofn/$(G)/flash-next/cpu_moe.cpp.o build/ofn/engine/cpu_exact.cpp.o
OBJFN   := $(OBJFN_K) build/ofn/$(G)/flash-next/model.cpp.o build/ofn/$(G)/flash-next/load.cpp.o build/ofn/$(H)/flash-next/experts.cpp.o build/ofn/$(G)/flash-next/api.cpp.o
FN_LIBS := $(LIBS) -L$(GGML)/build/bin -lggml-cpu -lggml-base -Wl,-rpath,$(GGML)/build/bin

build/ofn/misc.hip.o: $(MISCFN) $(HFN)
	@mkdir -p $(@D)
	printf '#include "%s"\n' $(MISCFN) > build/ofn/misc.hip
	$(CXX) $(HIPF) -I. $(IFN) -c -o $@ build/ofn/misc.hip
build/ofn/engine/cpu_exact.cpp.o: engine/cpu_exact.cpp $(wildcard engine/*.h)
	@mkdir -p $(@D)
	$(CXX) -O3 $(BASE) $(NOEX) -c -o $@ $<
build/ofn/%.hip.o: %.hip $(HFN)
	@mkdir -p $(@D)
	$(CXX) $(HIPF) $(IFN) -c -o $@ $<
build/ofn/$(G)/flash-next/model.cpp.o: $(G)/flash-next/model.cpp $(HFN)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -O3 -fno-rtti $(IFN) -c -o $@ $<
build/ofn/$(G)/flash-next/api.cpp.o: $(G)/flash-next/api.cpp $(HFN)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -Os -fno-rtti $(IFN) -c -o $@ $<
build/ofn/%.cpp.o: %.cpp $(HFN)
	@mkdir -p $(@D)
	$(CXX) $(CXXF) -O3 $(NOEX) $(IFN) -c -o $@ $<

build/libchrysalis_fn.so: $(OBJFN) build/o/sym.ver
	$(CXX) -shared -s -o $@ $(OBJFN) -Wl,--version-script=build/o/sym.ver $(FN_LIBS)

build/test_%_fn: tests/hip/test_%_fn.cpp $(OBJFN_K) $(HFN)
	@mkdir -p build
	$(CXX) $(TESTF) $(IFN) -o $@ $< -x none $(OBJFN_K) $(FN_LIBS)

build/test_linear_fn: tests/hip/test_linear_fn.cpp $(filter-out build/ofn/$(G)/flash-next/api.cpp.o,$(OBJFN)) $(HFN)
	@mkdir -p build
	$(CXX) $(TESTF) $(IFN) -o $@ $< -x none $(filter-out build/ofn/$(G)/flash-next/api.cpp.o,$(OBJFN)) $(FN_LIBS)

build/test_gdn_fn: tests/hip/test_gdn.hip

build/test_cpu_exact: tests/test_cpu_exact.cpp build/ofn/engine/cpu_exact.cpp.o $(wildcard engine/*.h)
	@mkdir -p build
	$(CXX) -O3 $(BASE) -I$(GGML)/ggml/include -fuse-ld=lld -o $@ $< build/ofn/engine/cpu_exact.cpp.o -L$(GGML)/build/bin -lggml-base -Wl,-rpath,$(GGML)/build/bin

kernels: build/test_quant build/test_attn build/test_gdn
	./build/test_quant data/models/qwen3.8-27b/qwen3.8-27b.gguf && ./build/test_attn && ./build/test_gdn

kernels_fn: build/test_quant_fn build/test_attn_fn build/test_gdn_fn build/test_mix_fn build/test_moe_fn build/test_cpujob_fn build/test_linear_fn \
            build/test_cpu_exact
	./build/test_quant_fn && ./build/test_attn_fn && ./build/test_gdn_fn && ./build/test_mix_fn && ./build/test_moe_fn && \
	./build/test_cpujob_fn && ./build/test_linear_fn && ./build/test_cpu_exact

TEST_BUILDS := build/llama_params build/ref_logits build/ref_logits_mm
define BACKEND_TESTS
	$(PY) tests/test_requests.py
	$(PY) tests/test_snapshot.py
	$(PY) tests/test_server.py
	$(PY) tests/compare_ref.py
	$(PY) tests/test_vision.py
endef

TEST_BUILDS_FN := build/ref_logits_fn build/ref_logits_mm_fn
define BACKEND_TESTS_FN
	$(PY) tests/test_snapshot.py --use qwen3.8-flash-next
	$(PY) tests/test_server.py --use qwen3.8-flash-next
	$(PY) tests/compare_fn.py
	$(PY) tests/test_vision.py --use qwen3.8-flash-next
endef

LLAMA_INC  := -I$(GGML)/include -I$(GGML)/ggml/include
LLAMA      := -O2 -std=c++17 $(LLAMA_INC)
LLAMA_LIBS := -L$(GGML)/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$(GGML)/build/bin:$(ROCM)/lib
CXX_HOST   := g++

.PHONY: kernels kernels_fn
