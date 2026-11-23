"""Refuse unless a job script equals the entdecay run's job script except run name, tag, account, save dir, constraint, nice and the MPS heartbeat lines.
usage: same_as_ent_mps.py <entdecay script> <new script> <ent run name> <ent prefix> <run name> <prefix> <ent constraint> <constraint>
                          <mps lines file> <ent heartbeat line> <ent trap line> <mps trap line> <ent nice> <nice>
"""

import os
import sys
from collections import Counter

TRAIN_PREFIX = "puffer train "
ACCOUNT_PREFIX = "#SBATCH --account="
CONSTRAINT_PREFIX = "#SBATCH --constraint="
NICE_PREFIX = "#SBATCH --nice="
SAVE_DIR_TOKEN = "<SAVE_DIR>"


def normalized_lines(path):
    save_dir = os.path.dirname(os.path.abspath(path))
    job_name = os.path.basename(path).removeprefix("sbatch_").removesuffix(".sh")
    text = open(path).read().replace(save_dir, SAVE_DIR_TOKEN).replace(job_name, "<JOB>")
    return text.split("\n")


def undo_mps(new_lines, mps_lines, ent_heartbeat, ent_trap, mps_trap):
    starts = [i for i in range(len(new_lines)) if new_lines[i:i + len(mps_lines)] == mps_lines]
    if len(starts) != 1 or new_lines.count(mps_trap) != 1:
        sys.exit(f"refusing: expected the MPS block once (found {len(starts)}) and the MPS trap once (found {new_lines.count(mps_trap)})")
    lines = new_lines[:starts[0]] + [ent_heartbeat] + new_lines[starts[0] + len(mps_lines):]
    lines[lines.index(mps_trap)] = ent_trap
    return lines


def main():
    (ent_path, new_path, ent_run_name, ent_prefix, run_name, prefix, ent_constraint, constraint,
     mps_file, ent_heartbeat, ent_trap, mps_trap, ent_nice, nice) = sys.argv[1:15]
    mps_lines = open(mps_file).read().rstrip("\n").split("\n")
    ent_lines = normalized_lines(ent_path)
    new_lines = undo_mps(normalized_lines(new_path), mps_lines, ent_heartbeat, ent_trap, mps_trap)
    if len(ent_lines) != len(new_lines):
        sys.exit(f"refusing: {len(new_lines)} lines (MPS block undone) vs {len(ent_lines)} in the entdecay script")
    train_line_count = 0
    for ent_line, new_line in zip(ent_lines, new_lines):
        if ent_line == new_line:
            continue
        if ent_line.startswith(ACCOUNT_PREFIX) and new_line.startswith(ACCOUNT_PREFIX):
            continue
        if ent_line == CONSTRAINT_PREFIX + ent_constraint and new_line == CONSTRAINT_PREFIX + constraint:
            continue
        if ent_line == NICE_PREFIX + ent_nice and new_line == NICE_PREFIX + nice:
            continue
        if not (ent_line.startswith(TRAIN_PREFIX) and new_line.startswith(TRAIN_PREFIX)):
            sys.exit(f"refusing: line differs:\n  entdecay: {ent_line}\n  new:      {new_line}")
        train_line_count += 1
        ent_tokens, new_tokens = Counter(ent_line.split()), Counter(new_line.split())
        added, removed = new_tokens - ent_tokens, ent_tokens - new_tokens
        if added != Counter([f"run_name={run_name}", f"tag={prefix}"]) or removed != Counter([f"run_name={ent_run_name}", f"tag={ent_prefix}"]):
            sys.exit(f"refusing: training tokens added {sorted(added)}, removed {sorted(removed)}")
        if f"train.data_dir={SAVE_DIR_TOKEN}" not in new_tokens:
            sys.exit("refusing: train.data_dir is not the run's save dir")
    if train_line_count != 1:
        sys.exit(f"refusing: expected exactly one differing training line, found {train_line_count}")
    print(f"same as the entdecay script except run_name, tag, account, save dir, constraint {ent_constraint} -> {constraint}, nice {ent_nice} -> {nice} and the MPS heartbeat lines")


if __name__ == "__main__":
    main()
