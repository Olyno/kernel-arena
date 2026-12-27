NVCC ?= nvcc
ARCH ?= sm_121a
OUT ?= libkv8_affine_opt.so

.PHONY: all clean

all: $(OUT)

$(OUT): challenger.cu kv8_affine_opt.cuh kv8_affine_opt.h
	$(NVCC) -O3 -arch=$(ARCH) -std=c++17 --shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror -Xptxas -v,-warn-spills -o $(OUT) challenger.cu

clean:
	rm -f $(OUT)
