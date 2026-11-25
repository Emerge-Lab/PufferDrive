"""torchrun check that NCCL all-reduce is correct across the GPUs, and its bus bandwidth on a 256 MB buffer."""

import os
import time

import torch
import torch.distributed as dist

BUFFER_FLOATS = 64 * 1024 * 1024
TIMED_REPEATS = 10


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = torch.full((BUFFER_FLOATS,), float(rank + 1), device="cuda")
    dist.all_reduce(buffer)
    expected = world * (world + 1) / 2
    if not torch.all(buffer == expected):
        raise RuntimeError(f"rank {rank}: all_reduce gave {buffer[0].item()}, expected {expected}")
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(TIMED_REPEATS):
        dist.all_reduce(buffer)
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / TIMED_REPEATS
    bus_gb_per_s = BUFFER_FLOATS * 4 * 2 * (world - 1) / world / seconds / 1e9
    if rank == 0:
        print(f"  NCCL all_reduce OK on {world} GPUs: 256 MB in {seconds * 1e3:.1f} ms, bus bandwidth {bus_gb_per_s:.1f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
