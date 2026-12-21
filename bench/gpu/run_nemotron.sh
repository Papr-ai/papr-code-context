#!/bin/bash
# Curation Bench, decision arm on NVIDIA Nemotron 3.5 Decision 8B (BF16) served by vLLM on one GPU.
# Startup script for a spot L4 VM (see launch_nemotron.sh). Metadata: bench=gs://.../curation_bench  out=gs://.../runs/<id>
#   repo=<git url>  ref=<branch or sha>  vectors=<vectors key>
# Writes <out>/{nemotron_*.json, vllm.log, run.log, DONE|FAILED}; shuts the VM down at the end.
umask 077
exec >> /var/log/nemo.log 2>&1; set -x
md() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
B=$(md bench); OUT=$(md out); REPO=$(md repo); REF=$(md ref); VEC=$(md vectors); W=/opt/nemo
mkdir -p $W/cb/data $W/cb/vecs && cd $W
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; }
up() { docker logs vllm > $W/vllm.log 2>&1 || true; gcloud storage cp -q /var/log/nemo.log $OUT/run.log; gcloud storage cp -q $W/vllm.log $W/cb/nemotron_*.json $OUT/ 2>/dev/null || true; }
fail() { echo "FAILED: $1" > $W/FAILED; up; gcloud storage cp -q $W/FAILED $OUT/FAILED; shutdown -h now; exit 1; }
trap up EXIT
# Progress: push the log every minute so the launcher (and CI) can see where a long run is.
( while sleep 60; do gcloud storage cp -q /var/log/nemo.log $OUT/run.log >/dev/null 2>&1; done ) &
for i in $(seq 1 90); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi || fail "no GPU"
# Model: pinned NVIDIA revision, public weights, no token. Bench data stays on this VM and the private bucket.
# The DL image ships the NVIDIA container toolkit but not Docker: install it and register the NVIDIA runtime.
if ! command -v docker >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q && apt-get install -y -q docker.io || fail "docker install"
  nvidia-ctk runtime configure --runtime=docker && systemctl restart docker || fail "nvidia runtime"
fi
SERVER=vllm
docker rm -f vllm >/dev/null 2>&1 || true  # a spot restart re-runs this script
if ! docker run -d --name vllm --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:nemotron-3.5-decision-8b nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --revision cb83b363e8cb \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92; then
  # Fail closed. Do not run an unpinned remote-code fallback with private data.
  fail "could not start pinned Nemotron server"
fi
echo "server=$SERVER"
gcloud storage cp -q "$B/dataset/v1/*" cb/data/ && gcloud storage cp -q "$B/vectors/$VEC/out/v10_int8/*" cb/vecs/ || fail "data"
[[ "$REF" =~ ^[0-9a-f]{40}$ ]] || fail "expected a full commit SHA"
rm -rf repo; git clone -q "$REPO" repo && (cd repo && git checkout -q --detach "$REF") || fail "clone"
rm -rf py; uv venv -q -p 3.12 py && VIRTUAL_ENV=$W/py uv pip install -q './repo[graph]' || fail "pip"
PAPR_MODEL_DIR=$("$W/py/bin/python" -I -c 'from papr_code_context import fetch_small; print(fetch_small())') || fail "query model"
export PAPR_MODEL_DIR HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
for i in $(seq 1 180); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break; sleep 10; done
curl -sf 127.0.0.1:8000/v1/models || fail "vllm did not start"
# Warm-up so the first timed request isn't a cold start.
curl -s 127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{"model":"nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16","state":{"x":"warm"},"questions":{"q":{"type":"noul","instructions":"Is this warm?"}}}'
R="$W/py/bin/python repo/bench/curation_bench.py cb/data cb/vecs"
echo "== bench start $(date -u +%T)"
# ARMS (metadata) = "layout:timeout ...", e.g. "accuracy:1.5 throughput:10". Finished arms are skipped after a restart.
ARMS=$(md arms | tr ';' ' '); ARMS=${ARMS:-"throughput:3"}
for a in $ARMS; do
  L=${a%%:*}; T=${a##*:}; F=cb/nemotron_${L}_${T}s.json
  gcloud storage ls $OUT/$(basename $F) >/dev/null 2>&1 && continue
  $R "$F" --rerank nemotron --layout "$L" --timeout "$T" && gcloud storage cp -q "$F" "$OUT/" || fail "historical replay"
done
if ! gcloud storage ls "$OUT/nemotron_product.json" >/dev/null 2>&1; then
  # Never upload a partial result on a spot restart.
  rm -f cb/product.tmp
  "$W/py/bin/python" repo/bench/product.py cb/data cb/vecs cb/product.tmp --rerank nemotron || fail "hook replay"
  gcloud storage cp -q cb/product.tmp "$OUT/nemotron_product.json" || fail "result upload"
fi
up; echo DONE > $W/DONE; gcloud storage cp -q $W/DONE $OUT/DONE
[ "$(md keep)" = 1 ] || shutdown -h now
