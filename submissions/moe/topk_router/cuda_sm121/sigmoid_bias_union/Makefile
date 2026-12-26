NVCC ?= nvcc
ARCH ?= sm_121a
OUT ?= libtopk_router_sigmoid.so

.PHONY: all clean

all: $(OUT)

$(OUT): challenger.cu sigmoid_bias_router.h
	$(NVCC) -O3 -arch=$(ARCH) -std=c++17 --shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror -Xptxas -v,-warn-spills -o $(OUT) challenger.cu

clean:
	rm -f $(OUT)
