.PHONY: help setup preprocess train-edge train-cloud experiment metrics dashboard clean

help:
	@echo "Available targets:"
	@echo "  setup       Install Python dependencies"
	@echo "  preprocess  Preprocess MIT-BIH into 10s windows"
	@echo "  train-edge  Train the lightweight edge CNN and export INT8 TFLite"
	@echo "  train-cloud Train the Hannun-style ResNet cloud model"
	@echo "  experiment  Run all 12 (pipeline x condition) experiments"
	@echo "  metrics     Recompute metrics.json from DynamoDB / CSV results"
	@echo "  dashboard   Launch the Streamlit results dashboard"
	@echo "  clean       Remove caches and build artifacts (keeps data/results)"

setup:
	pip install -r requirements.txt

preprocess:
	python models/preprocess_mitbih.py

train-edge:
	python models/edge/train_edge_model.py

train-cloud:
	python models/cloud/train_cloud_model.py

experiment:
	python run_experiments.py

metrics:
	python scripts/compute_metrics.py

dashboard:
	streamlit run dashboard.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ipynb_checkpoints -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info/
