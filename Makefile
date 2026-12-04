# Pipeline targets. Needs Docker with Compose v2 (`docker compose`) and a POSIX shell. README, "How to run".
.PHONY: help run logs status scores down demo-bad-record demo-lag demo-no-model

help: ## list the targets
	@awk -F':.*## ' '/^[a-z-]+:.*## /{printf "%-16s %s\n", $$1, $$2}' Makefile

run: ## start Redis, the scorer and the replay from an empty stream, then follow the logs (Ctrl+C stops following only)
	docker compose down --remove-orphans
	docker compose up --build --detach
	docker compose logs --follow producer scorer

logs: ## follow the logs again
	docker compose logs --follow producer scorer

status: ## stream lengths and the consumer group (pending = read but not acknowledged, lag = not read yet)
	@docker compose exec -T redis sh -c 'for s in sessions scores sessions:dead; do echo "$$s: $$(redis-cli XLEN $$s)"; done; redis-cli XINFO GROUPS sessions | paste - - | grep -E "^(consumers|pending|lag)" | tr "\t" " " | sed "s/ /: /"'

scores: ## export the scored output to output/scores.csv
	@mkdir -p output
	docker compose run --rm --no-deps -T scorer python -m src.export > output/scores.csv
	@echo "wrote output/scores.csv: $$(($$(wc -l < output/scores.csv) - 1)) sessions"

down: ## stop everything; the stream data is deleted
	docker compose down --remove-orphans

demo-bad-record: ## (pipeline running) a record too broken to trust is alerted for review; an unreadable message goes to sessions:dead
	docker compose exec -T redis redis-cli XADD sessions '*' data '{"session_id":"demo_broken_field","retry_count":"abc"}'
	docker compose exec -T redis redis-cli XADD sessions '*' data '{"session_id":"demo_trunc'
	docker compose exec -T redis redis-cli XADD sessions '*' note 'no data field'
	@sleep 1
	docker compose logs --since 5s scorer
	docker compose exec -T redis redis-cli XREVRANGE sessions:dead + - COUNT 2
	@docker compose ps --format '{{.Service}}: {{.Status}}' scorer

demo-lag: ## (restarts the pipeline) kill the scorer mid-replay, let sessions pile up, restart it: nothing lost or duplicated
	docker compose down --remove-orphans
	docker compose up --build --detach
	@sleep 6
	docker compose kill scorer
	@echo "--- scorer killed, the replay goes on; sessions wait in Redis:"
	@sleep 6
	@$(MAKE) --no-print-directory status
	docker compose start scorer
	docker compose wait producer
	@sleep 3
	docker compose logs --since 15s scorer | grep -v WARNING
	@echo "--- replay finished: sessions == scores and lag 0 means nothing was lost or scored twice:"
	@$(MAKE) --no-print-directory status

demo-no-model: ## (pipeline running) a scorer whose model will not load exits with an error; sessions wait for a working one
	docker compose stop scorer
	docker compose exec -T redis redis-cli XADD sessions '*' data '{"session_id":"demo_waiting"}'
	docker compose run --rm --no-deps -e MODEL_PATH=models/missing.joblib scorer || echo "--- the scorer exited with code $$?"
	@echo "--- no working scorer: the new session waits (lag 1):"
	@$(MAKE) --no-print-directory status
	docker compose start scorer
	@sleep 3
	@echo "--- working scorer back: lag 0"
	@$(MAKE) --no-print-directory status
