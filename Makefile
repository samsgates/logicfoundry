PY=.venv/bin/python
.PHONY: bootstrap migrate seed dev test e2e benchmark compose backup restore thinking-setup thinking-bench
bootstrap:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.lock
	cd apps/web && npm ci
migrate:
	.venv/bin/alembic upgrade head
seed:
	$(PY) -m logicfoundry.manage seed
dev:
	LF_DEMO=1 $(PY) -m scripts.dev
test:
	LF_DATA=$$(mktemp -d) $(PY) -m unittest discover -s tests -v
e2e:
	cd apps/web && npm run build
	$(PY) tests/integration.py --browser
benchmark:
	$(PY) -m scripts.benchmark
compose:
	docker compose up --build -d
backup:
	$(PY) -m scripts.backup create $(FILE)
restore:
	$(PY) -m scripts.backup restore $(FILE)

thinking-setup:
	$(PY) scripts/setup_thinking_model.py --start --benchmark
thinking-bench:
	$(PY) -m logicfoundry.manage thinking benchmark
