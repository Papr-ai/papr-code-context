#!/bin/bash
# Start run_nemotron.sh on a spot L4 and wait for DONE/FAILED. Deletes the VM at the end.
#   launch_nemotron.sh <bench prefix gs://.../curation_bench> <run id> <git ref> [vectors key]
# SOC 2 VM policy: project SSH keys blocked, purpose label set, VM deleted on exit.
set -euo pipefail
B=$1; RUN=$2; REF=$3; VEC=${4:-4596a3478f5b-ceddd7f112aa6}; ARMS=${5:-}
OUT="$B/runs/$RUN"; NAME=nemo-$(date +%s); ZONE=""
gcloud storage cp -q "$(dirname "$0")/run_nemotron.sh" "$OUT/run_nemotron.sh"
for z in us-central1-a us-central1-b us-central1-c us-east4-a us-east1-c us-east1-d us-west1-a us-west1-b; do
  if gcloud compute instances create "$NAME" --zone "$z" --machine-type g2-standard-8 --accelerator type=nvidia-l4,count=1 \
      --image-family pytorch-2-9-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release \
      --boot-disk-size 150 --maintenance-policy TERMINATE --scopes cloud-platform \
      --provisioning-model SPOT --instance-termination-action STOP --labels purpose=curation-bench \
      --metadata "startup-script-url=$OUT/run_nemotron.sh,bench=$B,out=$OUT,repo=https://github.com/Papr-ai/papr-code-context.git,ref=$REF,vectors=$VEC,arms=${ARMS// /;},install-nvidia-driver=True,block-project-ssh-keys=TRUE" \
      --quiet >/dev/null 2>&1; then ZONE=$z; break; fi
done
[ -n "$ZONE" ] || { echo "::error::no spot L4 capacity"; exit 1; }
echo "VM $NAME in $ZONE"
trap 'gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet >/dev/null 2>&1 || true' EXIT
for i in $(seq 1 240); do
  gcloud storage ls "$OUT/DONE" >/dev/null 2>&1 && { echo done; exit 0; }
  gcloud storage ls "$OUT/FAILED" >/dev/null 2>&1 && { gcloud storage cat "$OUT/FAILED"; gcloud storage cat "$OUT/run.log" | tail -40; exit 1; }
  st=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --format="value(status)" 2>/dev/null || echo GONE)
  [ "$st" = "TERMINATED" ] && gcloud compute instances start "$NAME" --zone "$ZONE" --quiet >/dev/null 2>&1 || true
  sleep 30
done
echo "::error::timed out"; exit 1
