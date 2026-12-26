.PHONY: install test test-network lint app access
install:
	pip install -r requirements-full.txt && pip install -e . --no-deps
test:
	python -m pytest
test-network:
	python -m pytest -m network
lint:
	ruff check .
access:
	python scripts/check_data_access.py --catalog all
app:
	streamlit run app.py
