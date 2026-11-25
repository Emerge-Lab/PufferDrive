"""Every 5 s: per-GPU memory and utilization (nvidia-smi) and busy CPU cores of this cgroup, appended to a CSV."""

import os
import subprocess
import sys
import time

SAMPLE_SECONDS = 5
MAX_SAMPLES = 24 * 3600 // SAMPLE_SECONDS


def cgroup_cpu_usec():
    for line in open("/proc/self/cgroup"):
        hierarchy, controllers, path = line.rstrip("\n").split(":", 2)
        if hierarchy == "0":
            stat = f"/sys/fs/cgroup{path}/cpu.stat"
            if os.path.exists(stat):
                return next(int(row.split()[1]) for row in open(stat) if row.startswith("usage_usec"))
        if "cpuacct" in controllers.split(","):
            for mount in ("cpu,cpuacct", "cpuacct,cpu", "cpuacct"):
                usage = f"/sys/fs/cgroup/{mount}{path}/cpuacct.usage"
                if os.path.exists(usage):
                    return int(open(usage).read()) // 1000
    return None


def gpu_rows():
    query = "--query-gpu=index,memory.used,memory.total,utilization.gpu"
    out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [[field.strip() for field in line.split(",")] for line in out.strip().splitlines()]


def main(csv_path):
    with open(csv_path, "w") as csv:
        csv.write("time,gpu,memory_used_mib,memory_total_mib,gpu_util_pct,busy_cores\n")
        last_usec, last_time = cgroup_cpu_usec(), time.time()
        for _ in range(MAX_SAMPLES):
            time.sleep(SAMPLE_SECONDS)
            usec, now = cgroup_cpu_usec(), time.time()
            busy_cores = "" if usec is None or last_usec is None else f"{(usec - last_usec) / 1e6 / (now - last_time):.1f}"
            last_usec, last_time = usec, now
            for index, used, total, util in gpu_rows():
                csv.write(f"{now:.0f},{index},{used},{total},{util},{busy_cores}\n")
            csv.flush()


if __name__ == "__main__":
    main(sys.argv[1])
