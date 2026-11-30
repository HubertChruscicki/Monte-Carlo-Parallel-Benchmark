CC = gcc
MPICC = mpicc
NVCC = nvcc
CFLAGS = -O3 -fopenmp -Wall -Wextra
COMMON_SRC = src/cli.c src/functions.c src/rng.c src/monte_carlo.c
COMMON_OBJ = build/cli.o build/functions.o build/rng.o build/monte_carlo.o
HDR = src/cli.h src/functions.h src/rng.h src/rng_core.h src/monte_carlo.h
TARGET = src/mc_app
MPI_TARGET = src/mc_mpi
CUDA_TARGET = src/mc_cuda

# RTX 5070 (sm_120) jest nowsza niż CUDA 12.4, więc kompilujemy dla sm_90; plik zawiera też
# kod PTX, który sterownik przy pierwszym uruchomieniu tłumaczy na kartę.
# Z nowszą CUDA (12.8+) można podać: make cuda NVCC_ARCH=-arch=sm_120
NVCC_ARCH = -arch=sm_90
# Dodatkowe flagi nvcc, np. gdy gcc jest nowszy niż obsługuje CUDA 12.4 (max gcc 13):
#   NVCC_EXTRA=-allow-unsupported-compiler make cuda   albo   make cuda NVCC_EXTRA="-ccbin g++-13"
NVCC_EXTRA ?=
NVCCFLAGS = -O3 $(NVCC_ARCH) $(NVCC_EXTRA)

# make       -> wersja OpenMP i sekwencyjna (mc_app)
# make mpi   -> wersja MPI (mc_mpi), wymaga mpicc
# make cuda  -> wersja CUDA (mc_cuda), wymaga nvcc
all: $(TARGET)

mpi: $(MPI_TARGET)

cuda: $(CUDA_TARGET)

$(TARGET): src/main.c $(COMMON_SRC) $(HDR)
	$(CC) $(CFLAGS) src/main.c $(COMMON_SRC) -o $(TARGET) -lm

$(MPI_TARGET): src/mpi_main.c $(COMMON_SRC) $(HDR)
	$(MPICC) $(CFLAGS) src/mpi_main.c $(COMMON_SRC) -o $(MPI_TARGET) -lm

# Części w C kompiluje gcc, nvcc kompiluje tylko kernel i łączy całość
build/%.o: src/%.c $(HDR)
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

$(CUDA_TARGET): src/cuda_main.cu $(COMMON_OBJ) $(HDR)
	$(NVCC) $(NVCCFLAGS) src/cuda_main.cu $(COMMON_OBJ) -o $(CUDA_TARGET) -lgomp -lm

clean:
	rm -f $(TARGET) $(MPI_TARGET) $(CUDA_TARGET)
	rm -rf build

.PHONY: all mpi cuda clean
