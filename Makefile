CUDA ?= /usr/local/cuda-13.1
NV = $(CUDA)/bin/nvcc -O3 -std=c++17
CX = g++ -O3 -std=c++17 -mavx2 -mfma -mf16c -march=znver2 -Wall -Wno-unused-result -Wno-misleading-indentation -DOCTO_CUDA -I$(CUDA)/include
H = $(wildcard src/*.hpp src/*.cuh)
O = $(addprefix build/,main.o serve.o session.o engine.o cache.o crew.o engram.o slices.o trunk.o helper.o batch_t.o batch_x.o batch.o)
build/octo: $(O)
	g++ -o $@ $(O) -L$(CUDA)/lib64 -lcudart_static -lcuda -lpthread -ldl -lrt
build/trunk.o: src/trunk.cu $(H)
	@mkdir -p build; rm -f $@; $(NV) -gencode arch=compute_120,code=sm_120 --resource-usage -c $< -o $@ 2>&1 | grep -E 'rror|warning|Used|spill' ; test -f $@
build/helper.o: src/helper.cu $(H)
	@mkdir -p build; rm -f $@; $(NV) -gencode arch=compute_86,code=sm_86 --resource-usage -c $< -o $@ 2>&1 | grep -E 'rror|warning|Used|spill' ; test -f $@
build/batch_t.o: src/batch_t.cu $(H)
	@mkdir -p build; rm -f $@; $(NV) -gencode arch=compute_120,code=sm_120 --resource-usage -c $< -o $@ 2>&1 | grep -E 'rror|warning|Used|spill|Compiling' ; test -f $@
build/batch_x.o: src/batch_x.cu $(H)
	@mkdir -p build; rm -f $@; $(NV) -gencode arch=compute_86,code=sm_86 --resource-usage -c $< -o $@ 2>&1 | grep -E 'rror|warning|Used|spill|Compiling' ; test -f $@
build/%.o: src/%.cpp $(H)
	@mkdir -p build; $(CX) -c $< -o $@
clean:
	rm -rf build
