"""Refuse unless a job script equals the entdecay run's job script except run name, tag, account and save dir.
usage: same_as_ent.py <entdecay script> <new script> <entdecay run name> <entdecay prefix> <run name> <prefix>
"""

import os
import sys
from collections import Counter

TRAIN_PREFIX = "puffer train "
ACCOUNT_PREFIX = "#SBATCH --account="
SAVE_DIR_TOKEN = "<SAVE_DIR>"


def normalized_lines(path):
    save_dir = os.path.dirname(os.path.abspath(path))
    job_name = os.path.basename(path).removeprefix("sbatch_").removesuffix(".sh")
    text = open(path).read().replace(save_dir, SAVE_DIR_TOKEN).replace(job_name, "<JOB>")
    return text.split("\n")


def main():
    ent_path, new_path, ent_run_name, ent_prefix, run_name, prefix = sys.argv[1:7]
    ent_lines, new_lines = normalized_lines(ent_path), normalized_lines(new_path)
    if len(ent_lines) != len(new_lines):
        sys.exit(f"refusing: {len(new_lines)} lines vs {len(ent_lines)} in the entdecay script")
    train_line_count = 0
    for ent_line, new_line in zip(ent_lines, new_lines):
        if ent_line == new_line:
            continue
        if ent_line.startswith(ACCOUNT_PREFIX) and new_line.startswith(ACCOUNT_PREFIX):
            continue
        if not (ent_line.startswith(TRAIN_PREFIX) and new_line.startswith(TRAIN_PREFIX)):
            sys.exit(f"refusing: line differs:\n  entdecay: {ent_line}\n  new:      {new_line}")
        train_line_count += 1
        ent_tokens, new_tokens = Counter(ent_line.split()), Counter(new_line.split())
        added, removed = new_tokens - ent_tokens, ent_tokens - new_tokens
        expected_added = Counter([f"run_name={run_name}", f"tag={prefix}"])
        expected_removed = Counter([f"run_name={ent_run_name}", f"tag={ent_prefix}"])
        if added != expected_added or removed != expected_removed:
            sys.exit(f"refusing: training tokens added {sorted(added)}, removed {sorted(removed)}")
        if new_line.split()[:3] != ent_line.split()[:3]:
            sys.exit(f"refusing: training command differs: {new_line.split()[:3]} vs {ent_line.split()[:3]}")
        if f"train.data_dir={SAVE_DIR_TOKEN}" not in new_tokens:
            sys.exit("refusing: train.data_dir is not the run's save dir")
    if train_line_count != 1:
        sys.exit(f"refusing: expected exactly one differing training line, found {train_line_count}")
    print("same as the entdecay script except run_name, tag, account and save dir")


if __name__ == "__main__":
    main()
