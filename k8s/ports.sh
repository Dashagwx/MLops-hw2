#!/usr/bin/env bash
# Открывает сервисы кластера на localhost и перезапускает проброс, если он оборвался.
# Держать терминал открытым, остановить: Ctrl+C
trap 'kill 0' EXIT
forward() {
  while true; do
    kubectl -n churn port-forward "svc/$1" "$2:$2" >/dev/null 2>&1
    echo "$(date +%T) проброс $1:$2 перезапущен"
    sleep 1
  done
}
forward api 8000 &
forward grafana 3000 &
forward prometheus 9090 &
echo "Порты 8000, 3000, 9090 открыты. Остановить: Ctrl+C"
wait
