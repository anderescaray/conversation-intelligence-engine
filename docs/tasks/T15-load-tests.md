# T15 · Load tests and service objectives

Lane E owns loadtest/, tests/load/, infra/grafana/, infra/prometheus/, this brief,
pyproject.toml and uv.lock. Production code, contracts, paid runs and deployment
changes outside these directories are out of scope.

## Acceptance

- Keep Locust in the optional loadtest group. Exercise the real API and graph
  with synthetic chat, a surge, expected 413/422 responses and concurrent probes.
  Use an isolated spool, local model substitutes and no external exporter.
- Report client p50/p95/p99 and compare worker vs inline CPU work with a loop
  timer in loadtest/README.md. Separate simulated results from production capacity.
- Provision a dedicated dashboard and recording and alert rules for the four
  online targets in [Architecture](../ARCHITECTURE.md#slos). Identify proxies
  explicitly. Intent macro-F1 remains an offline evaluation gate.
- Test dashboard wiring, thresholds, rule syntax and selectors against actual
  collectors. Run headless Locust against a disposable loopback app.
- Pass ruff, format check, pyright, pytest and lock checks and review independently.

## Safe execution from the repository root

Use two terminals. Run only on an isolated development machine with synthetic data.
The stub uses no provider client even when credentials are present.

```sh
uv run --group loadtest python -m loadtest.server
# In another terminal
uv run --group loadtest locust -f loadtest/locustfile.py --headless -u 8 -r 4 -t 30s Chat Probe
uv run --group loadtest pytest -m integration tests/load
```

For an explicitly authorized **billable** smoke only, use the existing single-request
production integration test with cached ML models, registry, Phoenix and provider
credentials as described in [the API guide](../../src/convintel/api/README.md).
Check the spending limit first. Retries and verification can add calls. Never point
Locust at this app or run the entire integration suite for a load test.

```sh
uv run --group ml pytest -m integration tests/api/test_production_app_integration.py
```
