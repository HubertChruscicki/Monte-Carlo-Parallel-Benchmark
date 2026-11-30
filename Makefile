CC = gcc
MPICC = mpicc
CFLAGS = -O3 -fopenmp -Wall -Wextra
COMMON_SRC = src/cli.c src/functions.c src/rng.c src/monte_carlo.c
HDR = src/cli.h src/functions.h src/rng.h src/monte_carlo.h
TARGET = src/mc_app
MPI_TARGET = src/mc_mpi

# make      -> wersja OpenMP i sekwencyjna (mc_app)
# make mpi  -> wersja MPI (mc_mpi), wymaga mpicc
all: $(TARGET)

mpi: $(MPI_TARGET)

$(TARGET): src/main.c $(COMMON_SRC) $(HDR)
	$(CC) $(CFLAGS) src/main.c $(COMMON_SRC) -o $(TARGET) -lm

$(MPI_TARGET): src/mpi_main.c $(COMMON_SRC) $(HDR)
	$(MPICC) $(CFLAGS) src/mpi_main.c $(COMMON_SRC) -o $(MPI_TARGET) -lm

clean:
	rm -f $(TARGET) $(MPI_TARGET)

.PHONY: all mpi clean
