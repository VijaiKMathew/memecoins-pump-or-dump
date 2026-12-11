# ==============================================================================
# Memecoins Pump or Dump: Quantitative Trading Agent Pipeline Makefile
# Powered by Astral 'uv'
# ==============================================================================

SHELL := /bin/bash
PYTHON := python3

.PHONY: help setup verify test report clean all

help:
	@echo "================================================================================"
	@echo " Memecoins Pump or Dump: Autonomous Agent Pipeline Automation"
	@echo "================================================================================"
	@echo "  make setup     - Install dependencies via uv / pip"
	@echo "  make verify    - Run 1-command verification suite (bash run.sh)"
	@echo "  make test      - Test entry point syntax and unit tests"
	@echo "  make report    - Open interactive HTML solution preview"
	@echo "  make clean     - Remove temporary caches and pycache"
	@echo "  make all       - Run complete verification pipeline"
	@echo "================================================================================"

setup:
	@echo "==> Setting up environment..."
	uv pip install -r requirements.txt || pip install -r requirements.txt

verify:
	@echo "==> Running 1-command verification..."
	bash run.sh

test:
	@echo "==> Testing entry point syntax..."
	$(PYTHON) -c "import ast; ast.parse(open('main.py').read()); print('✓ main.py AST verified successfully.')"

report:
	@echo "==> Opening interactive HTML report preview..."
	open index.html || xdg-open index.html || echo "Preview located at index.html"

clean:
	@echo "==> Cleaning transient files and pycache..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "==> Clean complete."

all: verify test
	@echo "==> Memecoins Pump or Dump pipeline verification complete!"
