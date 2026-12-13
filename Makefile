PY ?= python
# `make test OPENMP=OFF` builds single-threaded.
OPENMP ?= ON

# Pin the macOS 26 SDK: the installed linker can't parse the 27.0 SDK's .tbd files.
SDK26 := /Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk
ifneq ($(wildcard $(SDK26)),)
export SDKROOT ?= $(SDK26)
endif

.PHONY: build test clean

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQSIM_OPENMP=$(OPENMP) -DPython_EXECUTABLE=$$(which $(PY)) -Dpybind11_DIR=$$($(PY) -m pybind11 --cmakedir)
	cmake --build build -j

test: build
	ctest --test-dir build --output-on-failure
	$(PY) -m pytest -q

clean:
	rm -rf build python/qsim*.so
