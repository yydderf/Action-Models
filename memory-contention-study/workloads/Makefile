# Host-built (CPU-only) workloads. CUDA workloads build in a container: see build-cuda.sh.
CC      ?= gcc
CXX     ?= g++
CFLAGS  ?= -O3 -mcpu=cortex-a78ae -Wall -Wextra -Wno-unused-parameter
LDLIBS  = -lpthread -lm
BIN     = build/bin

all: $(BIN)/control_loop $(BIN)/cpu_aggressor $(BIN)/lidar_pipeline

$(BIN)/control_loop: control/control_loop.c common/jobs.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

$(BIN)/cpu_aggressor: aggressors/cpu_aggressor.c common/jobs.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

$(BIN)/lidar_pipeline: lidar/lidar_pipeline.cpp common/jobs.h | $(BIN)
	$(CXX) $(CFLAGS) -std=c++17 -o $@ $< $(LDLIBS)

$(BIN):
	mkdir -p $@

clean:
	rm -rf build

.PHONY: all clean
