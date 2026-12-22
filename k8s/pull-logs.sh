#!/usr/bin/env bash
# Копирует логи прогнозов из кластера в папку logs/ для src.retrain и monitoring.drift
set -euo pipefail
cd "$(dirname "$0")/.."

POD=$(kubectl -n churn get pod -l app=api --field-selector=status.phase=Running \
      -o jsonpath='{.items[0].metadata.name}')
mkdir -p logs
for name in predictions.jsonl feedback.jsonl; do
  kubectl -n churn cp -c api "$POD:/app/logs/$name" "logs/$name" || echo "в кластере пока нет $name"
done
wc -l logs/*.jsonl
