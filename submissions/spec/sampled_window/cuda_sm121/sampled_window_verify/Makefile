NVCC ?= nvcc
ARCH ?= sm_121a
OUT ?= libsampled_window_verify.so

.PHONY: all clean

all: $(OUT)

$(OUT): challenger.cu sampled_window_ops.cuh sampled_window_verify.h
	$(NVCC) -O3 -arch=$(ARCH) -std=c++17 --shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror -Xptxas -v,-warn-spills -o $(OUT) challenger.cu

clean:
	rm -f $(OUT)
