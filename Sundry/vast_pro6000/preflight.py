"""Checks the box before a smoke run: GPUs and torch arch support, usable CPU cores, RAM, disk, and a W&B write + read-back."""

import argparse
import os
import shutil
import subprocess
import sys
import time

GIB = 1024**3
RAM_PER_RANK_GIB = 40
MIN_FREE_DISK_GIB = 20
PROBE_POINTS = 3
PROBE_READ_RETRIES = 24
PROBE_READ_WAIT_SECONDS = 5


def gpu_table():
    query = "--query-gpu=index,name,memory.total,compute_cap,driver_version"
    out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    return [[field.strip() for field in line.split(",")] for line in out.strip().splitlines()]


def cgroup_cpu_quota():
    path = "/sys/fs/cgroup/cpu.max"
    if not os.path.exists(path):
        return None
    quota, period = open(path).read().split()
    return None if quota == "max" else int(quota) / int(period)


def physical_cores(cpus):
    cores = set()
    for cpu in cpus:
        topology = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        cores.add((open(f"{topology}/physical_package_id").read().strip(), open(f"{topology}/core_id").read().strip()))
    return len(cores)


def check_gpus(gpu_count, failures):
    import torch

    rows = gpu_table()
    for index, name, memory, cap, driver in rows:
        print(f"  GPU {index}: {name}, {memory}, compute {cap}, driver {driver}")
    if len(rows) < gpu_count:
        failures.append(f"{len(rows)} GPUs visible, need {gpu_count}")
        return
    major, minor = rows[0][3].split(".")
    # a cubin for sm_XY runs on any GPU of compute X.Z with Z >= Y
    runnable = [arch for arch in torch.cuda.get_arch_list() if arch[3:-1] == major and int(arch[-1]) <= int(minor)]
    arch = runnable[-1] if runnable else f"sm_{major}{minor}"
    if not runnable:
        failures.append(f"torch {torch.__version__} has no kernels for compute {major}.{minor} ({torch.cuda.get_arch_list()})")
    if torch.cuda.device_count() < gpu_count:
        failures.append(f"torch sees {torch.cuda.device_count()} GPUs")
        return
    for device in range(gpu_count):
        x = torch.randn(1024, 1024, device=f"cuda:{device}")
        if not torch.isfinite(x @ x).all():
            failures.append(f"matmul on cuda:{device} is not finite")
    print(f"  torch {torch.__version__} (CUDA {torch.version.cuda}) runs on all {gpu_count} GPUs, has {arch}")


def check_cpus(gpu_count, cores_per_rank, allow_few_cores, failures):
    allowed = sorted(os.sched_getaffinity(0))
    quota = cgroup_cpu_quota()
    usable = min(len(allowed), quota) if quota else len(allowed)
    physical = physical_cores(allowed)
    need = gpu_count * cores_per_rank
    print(f"  CPUs: {len(allowed)} allowed threads, {physical} physical cores, cgroup quota {quota or 'none'}; need {need} busy")
    if min(usable, physical) < need:
        message = f"only {min(usable, physical)} usable physical cores for {need} busy processes ({gpu_count} x {cores_per_rank})"
        if allow_few_cores:
            print(f"  WARNING: {message} (allowed by ALLOW_FEW_CORES=1; SPS will be low)")
        else:
            failures.append(message)


def check_memory_and_disk(gpu_count):
    total = next(int(line.split()[1]) * 1024 for line in open("/proc/meminfo") if line.startswith("MemTotal"))
    limit_path = "/sys/fs/cgroup/memory.max"
    if os.path.exists(limit_path) and open(limit_path).read().strip() != "max":
        total = min(total, int(open(limit_path).read()))
    free_disk = shutil.disk_usage(os.environ.get("WORK_DIR", "/workspace")).free
    print(f"  RAM {total / GIB:.0f} GiB (want >= {gpu_count * RAM_PER_RANK_GIB}), free disk {free_disk / GIB:.0f} GiB")
    if total < gpu_count * RAM_PER_RANK_GIB * GIB:
        print("  WARNING: RAM below the ~37 GiB per GPU the 20B run peaked at")
    if free_disk < MIN_FREE_DISK_GIB * GIB:
        print(f"  WARNING: less than {MIN_FREE_DISK_GIB} GiB free disk")


def check_wandb(failures):
    import wandb

    entity, group = os.environ["WANDB_ENTITY"], os.environ["WANDB_GROUP"]
    probe_name = f"vast_wandb_probe_{time.strftime('%m%d_%H%M%S')}"
    rows = []
    try:
        run = wandb.init(entity=entity, project="pufferdrive", group=group, id=probe_name, name=probe_name, job_type="probe",
                         dir=os.environ.get("WORK_DIR", "/workspace"), settings=wandb.Settings(console="off"))
        for step in range(PROBE_POINTS):
            run.log({"probe/value": float(step)}, step=step)
        run.finish()
        api = wandb.Api(timeout=30)
        for _ in range(PROBE_READ_RETRIES):
            rows = api.run(f"{entity}/pufferdrive/{probe_name}").history(keys=["probe/value"], pandas=False)
            if len(rows) == PROBE_POINTS:
                break
            time.sleep(PROBE_READ_WAIT_SECONDS)
    except Exception as error:
        failures.append(f"W&B: probe run failed ({type(error).__name__}: {error}); run push_to_box.sh to install the credential")
        return
    if len(rows) != PROBE_POINTS:
        failures.append(f"W&B: probe run {probe_name} shows {len(rows)} of {PROBE_POINTS} points after upload")
        return
    print(f"  W&B: wrote {PROBE_POINTS} points to {entity}/pufferdrive/{probe_name} and read them back")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--cores-per-rank", type=int, required=True)
    parser.add_argument("--allow-few-cores", type=int, default=0)
    args = parser.parse_args()
    failures = []
    print("preflight:")
    check_gpus(args.gpus, failures)
    check_cpus(args.gpus, args.cores_per_rank, args.allow_few_cores, failures)
    check_memory_and_disk(args.gpus)
    check_wandb(failures)
    if failures:
        print("PREFLIGHT FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("preflight passed")


if __name__ == "__main__":
    main()
