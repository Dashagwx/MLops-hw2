#!/usr/bin/env bash
# Выпуск текущей модели в Kubernetes.
# Образ получает тег по хешу модели, поэтому каждая версия модели - отдельная ревизия
# Deployment, и к ней можно откатиться: kubectl -n churn rollout undo deployment/api
set -euo pipefail
cd "$(dirname "$0")/.."

TAG=$(md5sum models/model.joblib | cut -c1-8)
echo "Модель $TAG: собираю образ churn-api:$TAG"
docker build -t "churn-api:$TAG" .

# minikube не видит образы локального Docker: загружаем образ в кластер
if [ "$(kubectl config current-context)" = "minikube" ]; then
  echo "Загружаю образ в minikube"
  minikube image load "churn-api:$TAG"
fi

sed -i "s/^    newTag: .*/    newTag: \"$TAG\"/" kustomization.yaml
kubectl apply -k .
kubectl -n churn annotate deployment/api deployment/drift --overwrite \
  kubernetes.io/change-cause="model $TAG" >/dev/null

kubectl -n churn rollout status deployment/api --timeout=300s
kubectl -n churn rollout status deployment/drift --timeout=300s
kubectl -n churn get pods
