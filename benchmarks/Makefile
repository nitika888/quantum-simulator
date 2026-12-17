# Benchmark stage: own simulator vs CUDA-Q (CPU and GPU), and H2 VQE on both.
#
#   make install        venv + pinned deps + build the core qsim module
#   make test           pytest (benchmarks/tests only; the core keeps its own `make test`)
#   make quick          GHZ n=20..21 and a 4-point H2 sweep into results/quick/ (< 2 min)
#   make all            tests, full GHZ benchmark, full H2 sweep, summary -> $(OUT)
#   make plots          redraw every plot from the CSVs in $(OUT)
#
# On a Mac, write to a separate folder so the headline (Colab GPU) results stay apart:
#   make all OUT=results/mac
# In Colab (no venv): make all PY=python GHZ_ARGS=--include-fp32

# Python version for the venv: the pinned requirements are tested on 3.12 (Mac and CI;
# Colab used its own 3.13). Plain python3 may be newer (Homebrew: 3.15), and CUDA-Q
# 0.17.0 and pyscf's h5py ship no wheels for it.
PY_VERSION ?= 3.12
PYTHON  ?= python$(PY_VERSION)
VENV    ?= .venv
PY      ?= $(VENV)/bin/python
OUT     ?= results
GHZ_ARGS ?=
H2_ARGS  ?=
PY_ABS  := $(shell command -v $(PY) 2>/dev/null || echo $(abspath $(PY)))

.PHONY: install venv deps build test quick ghz h2 plots summary all

install: venv deps build

venv:
ifeq ($(PY),$(VENV)/bin/python)
	@test -x $(PY) || command -v $(PYTHON) >/dev/null || \
	  { echo "$(PYTHON) not found. macOS: brew install python@$(PY_VERSION)"; exit 1; }
	test -x $(PY) || $(PYTHON) -m venv $(VENV)
	@$(PY) -c 'import sys; sys.exit("%d.%d" % sys.version_info[:2] != "$(PY_VERSION)")' || \
	  { echo "$(VENV) uses $$($(PY) -V), not Python $(PY_VERSION): delete the $(VENV) folder and run make install again"; exit 1; }
endif

deps:
	$(PY) -m pip install -r requirements.txt

# Builds ../python/qsim*.so with the core's own Makefile (no core files change).
build:
	$(MAKE) -C .. build PY=$(PY_ABS)

test:
	$(PY) -m pytest -q

quick:
	$(PY) src/ghz_benchmark.py --quick $(GHZ_ARGS)
	$(PY) src/h2_vqe.py --quick $(H2_ARGS)
	$(PY) src/summarize.py results/quick

ghz:
	$(PY) src/ghz_benchmark.py --out-dir $(OUT) $(GHZ_ARGS)

h2:
	$(PY) src/h2_vqe.py --out-dir $(OUT) $(H2_ARGS)

plots:
	@if [ -f $(OUT)/ghz_benchmark.csv ]; then $(PY) src/ghz_benchmark.py --plot-only --out-dir $(OUT); \
	  else echo "no $(OUT)/ghz_benchmark.csv: skipping the GHZ plot"; fi
	@if [ -f $(OUT)/h2_meta.json ]; then $(PY) src/h2_vqe.py --plot-only --out-dir $(OUT); \
	  else echo "no $(OUT)/h2_meta.json: skipping the H2 plots"; fi

summary:
	$(PY) src/summarize.py $(OUT)

all: test ghz h2 summary
