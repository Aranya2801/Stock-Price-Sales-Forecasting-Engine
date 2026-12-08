.PHONY: install data stocks sales sim figures results app test

install:
	pip install -e ".[app,dev]"

data:
	python -c "from fcengine.data import download_all; download_all()"

stocks:
	python scripts/run_experiment.py --domain stocks

sales:
	python scripts/run_experiment.py --domain sales

sim:
	python scripts/simulate_combination.py

figures:
	python scripts/make_figures.py

results: stocks sales sim figures

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q
