CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -std=c11
LDFLAGS = -lm

ifdef OPENMP
CFLAGS += -fopenmp
endif

TARGET = cpu_benchmark
SRC = cpu_benchmark.c

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)
	@echo "Build successful: ./$(TARGET)"

run: $(TARGET)
	mkdir -p ../results
	./$(TARGET)

clean:
	rm -f $(TARGET)

# OpenMP build
openmp:
	$(MAKE) OPENMP=1
