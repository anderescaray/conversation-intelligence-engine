"""Resolve each dashboard and alert reference down to the actual exporters."""

import json
import shutil
import subprocess
from pathlib import Path

import promql_parser as q
import pytest
import yaml
from prometheus_client import Histogram

from convintel.llm.metrics import LLM_COST_USD
from convintel.telemetry import (
    ASR_REALTIME_FACTOR,
    OPERATOR_ERRORS_TOTAL,
    PIPELINE_LATENCY_SECONDS,
    REQUESTS_TOTAL,
)

INFRA = Path(__file__).resolve().parents[2] / "infra"
PROM = INFRA / "prometheus"
LIMITS = {
    "convintel:text_latency_seconds:p95_5m": (4, "s"),
    "convintel:voice_rtf:p95_5m": (0.5, "none"),
    "convintel:pipeline_errors:ratio_1h": (0.01, "percentunit"),
    "convintel:cost_usd_per_conversation:mean_1h": (0.005, "currencyUSD"),
}


def test_dashboard_and_alerts() -> None:
    config = yaml.safe_load((PROM / "prometheus.yml").read_text())
    assert "convintel-api" in {job["job_name"] for job in config["scrape_configs"]}
    assert "slo.rules.yml" in config["rule_files"]
    rules = yaml.safe_load((PROM / "slo.rules.yml").read_text())["groups"][0]["rules"]
    records = {r["record"]: r["expr"] for r in rules if "record" in r}
    alerts = {r["alert"]: r for r in rules if "alert" in r}
    assert records.keys() == LIMITS.keys()
    assert len(alerts) == 4
    for alert in alerts.values():
        q.parse(alert["expr"])
        assert alert["for"] == "5m" and alert["annotations"]["summary"]
    assert {r["expr"] for r in alerts.values()} == {
        f"{name} >= {limit}" for name, (limit, _) in LIMITS.items()
    }
    for expr in records.values():
        check_selectors(expr)

    dashboard = json.loads((INFRA / "grafana/dashboards/slos.json").read_text())
    panels = dashboard["panels"]
    assert len({p["id"] for p in panels}) == len(panels) == 4
    assert {p["targets"][0]["expr"] for p in panels} == records.keys()
    for panel in panels:
        assert panel["datasource"]["uid"] == "prometheus"
        (target,) = panel["targets"]
        assert isinstance(q.parse(target["expr"]), q.VectorSelector)
        limit, unit = LIMITS[target["expr"]]
        defaults = panel["fieldConfig"]["defaults"]
        assert defaults["unit"] == unit
        assert defaults["thresholds"]["steps"][-1]["value"] == limit


def check_selectors(expr: str) -> None:
    metrics: dict[str, set[str]] = {}
    for collector in (
        PIPELINE_LATENCY_SECONDS,
        ASR_REALTIME_FACTOR,
        REQUESTS_TOTAL,
        OPERATOR_ERRORS_TOTAL,
        LLM_COST_USD,
    ):
        labels = set(collector._labelnames)
        if isinstance(collector, Histogram):
            metrics[collector._name + "_bucket"] = labels | {"le"}
            metrics[collector._name + "_count"] = labels
        else:
            metrics[collector._name + "_total"] = labels

    def visit(node: q.Expr) -> None:
        if isinstance(node, q.VectorSelector):
            assert node.name in metrics
            selectors = {m.name: m.value for m in node.matchers.matchers}
            assert selectors.pop("job") == "convintel-api"
            assert selectors.keys() <= metrics[node.name]
        if isinstance(node, q.AggregateExpr) and node.modifier:
            assert node.modifier.labels == ["le"]
            assert "_bucket" in str(node.expr)

    q.walk(q.parse(expr), visit)


@pytest.mark.skipif(not shutil.which("promtool"), reason="requires Prometheus CLI")
def test_promtool() -> None:
    subprocess.run(["promtool", "check", "config", "prometheus.yml"], cwd=PROM, check=True)
    subprocess.run(["promtool", "test", "rules", "slo.test.yml"], cwd=PROM, check=True)
