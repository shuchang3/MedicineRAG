PYTHON ?= .venv/bin/python
export PYTHON
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: serve test local live audit
serve:
	PGOPTIONS="-c default_transaction_read_only=on" $(PYTHON) -m api

test:
	bash scripts/test.sh offline

local:
	bash scripts/test.sh local

live:
	bash scripts/test.sh live --public-only

audit:
	$(PYTHON) scripts/check_public.py
