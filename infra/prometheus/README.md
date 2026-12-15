# Conversation service objectives

From the **main checkout** root, add the rules mount when starting the local stack.
The base Compose file mounts only prometheus.yml. Keep both files on subsequent
Compose commands. Restart Prometheus after rule edits.

```sh
docker compose -f infra/docker-compose.yml -f infra/prometheus/compose.rules.yml up -d
```

Check the [rules](http://localhost:9090/rules) for eight healthy evaluations,
then open [Conversation service objectives](http://localhost:3000/d/convintel-slos).
Only convintel-api on host port 8000 contributes. The demo and default isolated
load server are excluded. Firing warnings appear in Prometheus after five
continuous minutes at or above target. This stack has no notification receiver.

- The pooled 5-minute p95s use pipeline time for text (HTTP overhead excluded)
  and ASR time divided by audio duration for voice (downstream analysis excluded).
- The hourly error proxy divides 5xx plus operator failures by successful and
  server-error requests to the three analysis routes. This includes failed-open
  operators and excludes rejected clients. The sum bounds the observed union
  from above because failures can overlap. A first event before the first
  scrape of a new label set can be missed by increase(). Exact attribution
  needs one outcome counter per analysis request.
- Cost divides reported dollars by pipeline attempts over one hour. Unknown
  prices can understate cost. Missing cost series or idle denominators give
  no reading. No data never proves compliance.
- Intent macro-F1 remains a golden-set evaluation outside Prometheus.

Run `uv run pytest tests/load/test_slos.py`. With promtool on PATH this also
validates Prometheus configuration and replays synthetic series through the alerts.
