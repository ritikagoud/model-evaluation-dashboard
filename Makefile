data:
	python scripts/download_data.py
run:
	python -m evalboard
rebuild:
	python -m evalboard --skip-training
test:
	python -m unittest discover -s tests -v
