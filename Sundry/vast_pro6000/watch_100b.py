"""Run on Torch (in tmux): every --every seconds check the vast box, relaunch training if it died, back up the latest checkpoint,
and log W&B progress. Lines with ALERT need a human; it never changes the bid or destroys anything."""

import argparse
import json
import os
import subprocess
import time
import zipfile
from datetime import datetime, timezone

VASTAI = os.path.expanduser("~/.local/bin/vastai")
STATE_DIR = "/workspace/vast100b"
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new"]
WANDB_QUERY = 'query($n:String!){project(name:"pufferdrive",entityName:"emerge_"){run(name:$n){state heartbeatAt summaryMetrics}}}'
COMMAND_SECONDS = 120
RELAUNCH_SECONDS = 600
COPY_SECONDS = 900
MIN_FREE_DISK_GB = 10


def run(command, timeout_seconds):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds)


class Watch:
    def __init__(self, args):
        self.args = args
        self.backup_dir = args.backup_dir or f"/scratch/ag11023/experiments/vast100b_{args.run_name}"
        self.remote_run_dir = f"/workspace/runs_100b/{args.run_name}"
        self.backup_state_path = os.path.join(self.backup_dir, "backup_state.json")
        self.last_progress = None
        os.makedirs(self.backup_dir, exist_ok=True)

    def log(self, message):
        line = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}"
        print(line, flush=True)
        with open(os.path.join(self.backup_dir, "watch.log"), "a") as log_file:
            log_file.write(line + "\n")
        with open(os.path.join(self.backup_dir, "status.txt"), "w") as status_file:
            status_file.write(line + "\n")

    def ssh(self, target, command, timeout_seconds):
        user_host, port = target
        return run(["ssh", "-p", port, *SSH_OPTIONS, user_host, command], timeout_seconds)

    def scp(self, target, remote_path, local_path):
        user_host, port = target
        partial_path = local_path + ".partial"
        result = run(["scp", "-q", "-P", port, *SSH_OPTIONS, f"{user_host}:{remote_path}", partial_path], COPY_SECONDS)
        if result.returncode != 0:
            return False
        # torch.save writes a zip archive; a bad CRC means a broken copy, so the previous good copy is kept
        if local_path.endswith(".pt") and zipfile.ZipFile(partial_path).testzip() is not None:
            return False
        os.replace(partial_path, local_path)
        return True

    def box_target(self):
        url = run([VASTAI, "ssh-url", str(self.args.instance)], COMMAND_SECONDS).stdout.strip()
        user_host, port = url.removeprefix("ssh://").rsplit(":", 1)
        return user_host, port

    def box_state(self, target):
        result = self.ssh(target, f"bash {STATE_DIR}/status_100b.sh", COMMAND_SECONDS)
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

    def wandb_progress(self):
        payload = json.dumps({"query": WANDB_QUERY, "variables": {"n": self.args.run_name}})
        result = run(["curl", "-s", "--netrc", "-H", "Content-Type: application/json", "-d", payload, "https://api.wandb.ai/graphql"], COMMAND_SECONDS)
        wandb_run = json.loads(result.stdout)["data"]["project"]["run"]
        if wandb_run is None:
            return None
        summary = json.loads(wandb_run["summaryMetrics"] or "{}")
        heartbeat = datetime.fromisoformat(wandb_run["heartbeatAt"].replace("Z", "+00:00"))
        return {"state": wandb_run["state"], "agent_steps": summary.get("agent_steps", 0), "sps": summary.get("SPS", 0),
                "heartbeat_age_seconds": (datetime.now(timezone.utc) - heartbeat).total_seconds()}

    def backup(self, target, state, final):
        backup_state = json.load(open(self.backup_state_path)) if os.path.exists(self.backup_state_path) else {}
        checkpoint_unix = int(state.get("checkpoint_unix", 0))
        due = time.time() - backup_state.get("copied_unix", 0) >= self.args.backup_every
        if not final and (not due or checkpoint_unix <= backup_state.get("checkpoint_unix", 0)):
            return
        if not self.scp(target, f"{self.remote_run_dir}/trainer_state.pt", os.path.join(self.backup_dir, "trainer_state.pt")):
            self.log("ALERT checkpoint backup failed")
            return
        small_files = [f"{self.remote_run_dir}/config.yaml", f"{STATE_DIR}/launches.tsv", f"{STATE_DIR}/launcher.log", f"{STATE_DIR}/run.env"]
        if final:
            small_files.append(f"{self.remote_run_dir}/final_model.pt")
        for remote_path in small_files:
            self.scp(target, remote_path, os.path.join(self.backup_dir, os.path.basename(remote_path)))
        json.dump({"copied_unix": time.time(), "checkpoint_unix": checkpoint_unix}, open(self.backup_state_path, "w"))
        self.log(f"backed up trainer_state.pt ({int(state.get('checkpoint_bytes', 0)) / 1e6:.0f} MB, written "
                 f"{datetime.fromtimestamp(checkpoint_unix, timezone.utc):%H:%M:%SZ})" + (" + final_model.pt" if final else ""))

    def check(self):
        instance = json.loads(run([VASTAI, "show", "instance", str(self.args.instance), "--raw"], COMMAND_SECONDS).stdout)
        bid_text = f"bid ${instance.get('dph_base', 0):.2f}/h, machine min bid ${instance.get('min_bid', 0):.2f}/h"
        if instance.get("actual_status") != "running":
            self.log(f"ALERT box not running: actual={instance.get('actual_status')} intended={instance.get('intended_status')} ({bid_text}); "
                     "if outbid, it resumes when priority returns, or raise the bid: vastai change bid <id> --price <$/h>")
            return False
        target = self.box_target()
        state = self.box_state(target)
        if not state:
            self.log("ALERT box is running but the status script gave no answer over ssh")
            return False
        if state["finished"] == "1":
            self.backup(target, state, final=True)
            self.log(f"ALERT FINISHED: {self.args.run_name} wrote final_model.pt; backed up; destroy the box when done")
            return True
        if state["halted"] == "1":
            self.log("ALERT launcher HALTED (too many launches in an hour); see launcher.log, then remove /workspace/vast100b/HALT")
        elif state["training_running"] == "0":
            self.log("training not running and not finished: relaunching")
            relaunch = self.ssh(target, f"bash {STATE_DIR}/launch_100b.sh", RELAUNCH_SECONDS)
            self.log(("relaunch output: " if relaunch.returncode == 0 else "ALERT relaunch failed: ") + " | ".join(relaunch.stdout.strip().splitlines()[-3:]))
            state = self.box_state(target) or state
        if int(state.get("disk_free_gb") or 0) < MIN_FREE_DISK_GB:
            self.log(f"ALERT only {state.get('disk_free_gb')} GB free on the box")
        progress = self.wandb_progress()
        if progress is None:
            self.log(f"box running ({bid_text}), training_running={state['training_running']}, launches={state['launches']}; W&B run not found yet")
        else:
            rate_text = ""
            if self.last_progress and progress["agent_steps"] > self.last_progress[0]:
                rate_text = f", {(progress['agent_steps'] - self.last_progress[0]) / (time.time() - self.last_progress[1]) / 1e3:.0f}K steps/s since last check"
            self.last_progress = (progress["agent_steps"], time.time())
            self.log(f"box running ({bid_text}), training_running={state['training_running']}, launches={state['launches']}, "
                     f"W&B {progress['state']} at {progress['agent_steps'] / 1e9:.3f}B steps, SPS {progress['sps'] / 1e3:.0f}K{rate_text}, "
                     f"heartbeat {progress['heartbeat_age_seconds'] / 60:.0f} min ago")
            if state["training_running"] == "1" and progress["heartbeat_age_seconds"] > self.args.stale_after:
                self.log(f"ALERT W&B heartbeat is {progress['heartbeat_age_seconds'] / 60:.0f} min old while training runs (hang?)")
        self.backup(target, state, final=False)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance", type=int)
    parser.add_argument("run_name")
    parser.add_argument("--every", type=int, default=600)
    parser.add_argument("--backup-every", type=int, default=7200)
    parser.add_argument("--stale-after", type=int, default=1800)
    parser.add_argument("--backup-dir")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    watch = Watch(args)
    while True:
        try:
            finished = watch.check()
        except Exception as error:
            watch.log(f"ALERT watchdog check failed: {type(error).__name__}: {error}")
            finished = False
        if finished or args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
