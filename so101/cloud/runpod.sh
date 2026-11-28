#!/bin/bash
# RunPod via GraphQL. Start a pod that runs cloud/job.sh by itself (and deletes itself after).
#   HF_TOKEN DATASET MODEL_REPO DEADLINE TRAIN_ARGS [CLOUD=SECURE|COMMUNITY] \
#     cloud/runpod.sh up <name> <gpu-type-id> [<gpu-type-id> ...]    (first one available wins)
#   cloud/runpod.sh ls | gpus | log <pod-id> | rm <pod-id>
set -euo pipefail
cd "$(dirname "$0")"
[ -f .secrets ] && { set -a; . ./.secrets; set +a; }
gql() {  # $1 = graphql query string
  python3 -c 'import json,sys;print(json.dumps({"query":sys.argv[1]}))' "$1" |
    curl -sS -m 60 -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -d @- https://api.runpod.io/graphql
}
case "${1:-}" in
  ls) gql 'query { myself { clientBalance pods { id name desiredStatus costPerHr machine { gpuDisplayName } runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort } } } } }' | python3 -m json.tool; exit;;
  gpus) gql 'query { gpuTypes { id displayName memoryInGb securePrice communityPrice lowestPrice(input: {gpuCount: 1}) { stockStatus } } }' |
    python3 -c 'import sys,json
for g in json.load(sys.stdin)["data"]["gpuTypes"]:
    if (g["memoryInGb"] or 0) >= 40: print(g["securePrice"], g["communityPrice"], (g.get("lowestPrice") or {}).get("stockStatus"), g["id"], sep="\t")'; exit;;
  rm) gql "mutation { podTerminate(input: {podId: \"$2\"}) }"; echo; exit;;
  log)  # ssh in and tail the job log
    p=$(gql "query { pod(input: {podId: \"$2\"}) { runtime { ports { ip isIpPublic privatePort publicPort } } } }" |
      python3 -c 'import sys,json
for x in (json.load(sys.stdin)["data"]["pod"]["runtime"] or {}).get("ports") or []:
    if x["privatePort"] == 22 and x["isIpPublic"]: print(x["ip"], x["publicPort"])' | head -1)
    [ -n "$p" ] || { echo "pod not up yet"; exit 1; }
    set -- $p; exec ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$2" root@"$1" "tail -n ${N:-30} /root/job.log";;
  up) shift;;
  *) sed -n 2,5p "$0"; exit 1;;
esac
NAME=$1; shift
export JOB_B64=$(base64 -w0 job.sh) NAME
for GPU in "$@"; do
  q=$(GPU=$GPU python3 - <<'EOF'
import json, os
e = os.environ
env = {"HF_TOKEN": e["HF_TOKEN"], "DATASET": e["DATASET"], "MODEL_REPO": e["MODEL_REPO"],
       "DEADLINE": e["DEADLINE"], "TRAIN_ARGS": e["TRAIN_ARGS"], "RUN_NAME": e["NAME"],
       "RP_KEY": e["RUNPOD_API_KEY"], "JOB_B64": e["JOB_B64"], "WAIT_GATED": e.get("WAIT_GATED", ""),
       "PUBLIC_KEY": open(os.path.expanduser("~/.ssh/id_rsa.pub")).read().strip()}
envs = ", ".join(f"{{key: {json.dumps(k)}, value: {json.dumps(v)}}}" for k, v in env.items())
cmd = "bash -c 'echo $JOB_B64 | base64 -d > /root/job.sh; (bash /root/job.sh > /root/job.log 2>&1 &); exec /start.sh'"
print(f"""mutation {{ podFindAndDeployOnDemand(input: {{
  cloudType: {e.get("CLOUD", "SECURE")}, gpuCount: 1, gpuTypeId: {json.dumps(e["GPU"])},
  name: {json.dumps("so101-" + e["NAME"])},
  imageName: {json.dumps(e.get("POD_IMAGE", "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"))},
  dockerArgs: {json.dumps(cmd)}, containerDiskInGb: 150, volumeInGb: 0, ports: "22/tcp",
  supportPublicIp: true, env: [{envs}] }}) {{ id costPerHr machine {{ gpuDisplayName }} }} }}""")
EOF
)
  r=$(gql "$q")
  if echo "$r" | grep -q '"id"'; then echo "$NAME: $r"; exit 0; fi
  echo "$NAME: $GPU not available: $(echo "$r" | head -c 200)"
done
exit 1
