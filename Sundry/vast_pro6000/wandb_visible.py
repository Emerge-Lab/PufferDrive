"""Run on the Torch login node: lists a W&B group's runs (default vast_pro6000_scaling) with state and last logged values, via curl --netrc."""

import json
import subprocess
import sys

QUERY = 'query($f:JSONString){project(name:"pufferdrive",entityName:"emerge_"){runs(filters:$f,first:100){edges{node{name state heartbeatAt summaryMetrics}}}}}'

group = sys.argv[1] if len(sys.argv) > 1 else "vast_pro6000_scaling"
payload = {"query": QUERY, "variables": {"f": json.dumps({"group": group})}}
out = subprocess.run(["curl", "-s", "--netrc", "-H", "Content-Type: application/json", "-d", json.dumps(payload), "https://api.wandb.ai/graphql"],
                     capture_output=True, text=True, check=True).stdout
nodes = sorted((edge["node"] for edge in json.loads(out)["data"]["project"]["runs"]["edges"]), key=lambda node: node["heartbeatAt"])
print(f"{len(nodes)} runs in emerge_/pufferdrive group {group}")
for node in nodes:
    summary = json.loads(node["summaryMetrics"] or "{}")
    values = {key: summary[key] for key in ("agent_steps", "SPS", "probe/value") if key in summary}
    print(f"  {node['name']:42s} {node['state']:9s} last heartbeat {node['heartbeatAt']}  {values}")
