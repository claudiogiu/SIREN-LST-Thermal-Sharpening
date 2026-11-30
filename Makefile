.PHONY: all install run lint clean-data

# Step 1: Environment provisioning
install:
	@echo "[ENVIRONMENT PROVISIONING] Synchronization of the virtual environment initiated."
	@uv sync >/dev/null 2>&1
	@echo "[ENVIRONMENT PROVISIONING] Virtual environment successfully synchronized."

# Step 2: Study execution
run: install
	@echo "[STUDY EXECUTION] Downscaling experiment and figure rendering initiated."
	@uv run python -m src.main >/dev/null 2>&1
	@echo "[STUDY EXECUTION] Downscaling experiment and figure rendering successfully completed."

# Step 3: Static analysis
lint: install
	@echo "[STATIC ANALYSIS] Ruff analysis of the source initiated."
	@uv run ruff check src >/dev/null 2>&1
	@echo "[STATIC ANALYSIS] Ruff analysis of the source successfully completed."

# Step 4: Data cache removal
clean-data:
	@echo "[DATA CACHE REMOVAL] Removal of the downloaded and processed data initiated."
	@rm -rf data >/dev/null 2>&1
	@echo "[DATA CACHE REMOVAL] Downloaded and processed data successfully removed."

# Master target: full pipeline execution
all: install lint run
