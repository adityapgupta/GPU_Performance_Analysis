#!/usr/bin/env python3

import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
from run import BASELINE, Config, main, run_device_benchmark  # noqa: E402


def configurations(args):
    result = [
        BASELINE,
        Config("loss_item", item_reads=1),
        Config("loss_item_4", item_reads=4),
        Config("batch_1", batch_size=1),
        Config("batch_2", batch_size=2),
        Config("pinned_blocking", pin_memory=True),
        Config("pageable_nonblocking", non_blocking=True),
        Config("workers_2", workers=2),

        Config("pinned_nonblocking", pin_memory=True, non_blocking=True),

        Config("overlap_stream", pin_memory=True, non_blocking=True, overlap_stream=True),
        Config("combined_small_batch_item", batch_size=1, item_reads=1),
        Config(
            "combined_workers_overlap",
            workers=2,
            pin_memory=True,
            non_blocking=True,
            overlap_stream=True,
        ),
    ]

    controls = {
        "pinned_nonblocking": ["pinned_blocking", "pageable_nonblocking"],
        "overlap_stream": ["pinned_nonblocking"],
        "combined_small_batch_item": ["batch_1", "loss_item"],
        "combined_workers_overlap": ["workers_2", "overlap_stream"],
    }
    # Only host reads differ.

    scenarios = {
        "base": {},
        "pinned_blocking": {"pin_memory": True},
        "pageable_nonblocking": {"non_blocking": True},
        "pinned_nonblocking": {"pin_memory": True, "non_blocking": True},
        "overlap": {"pin_memory": True, "non_blocking": True, "overlap_stream": True},
        "loss_item": {"item_reads": 1},
        "monitor_gpu": {"monitor_sync_tensors": True},
        "multi_sync": {"monitor_sync_tensors": True, "sync_multi": True, "item_reads": 1},
        "small_batch": {"batch_size": 1},
        "small_item": {"batch_size": 1, "item_reads": 1},
        "small_monitor_gpu": {"batch_size": 1, "monitor_sync_tensors": True},
        "small_multi": {
            "batch_size": 1,
            "monitor_sync_tensors": True,
            "sync_multi": True,
            "item_reads": 1,
        },
    }

    modes = [
        ("fp32", "fp32", "eager"),
        ("amp", "amp_fp16", "eager"),
        ("flash", "amp_fp16", "flash"),
    ]

    for mode, precision, attention in modes:
        for name, kwargs in scenarios.items():
            candidate = f"scenario_{mode}_{name}"
            result.append(
                Config(
                    candidate,
                    precision=precision,
                    attention=attention,
                    **kwargs,
                )
            )
            references = [] if name == "base" else [f"scenario_{mode}_base"]
            if mode != "fp32":
                references.append(f"scenario_fp32_{name}")
            if mode == "flash":
                references.append(f"scenario_amp_{name}")
            if name == "pinned_nonblocking":
                references.extend(
                    f"scenario_{mode}_{setting}"
                    for setting in ("pinned_blocking", "pageable_nonblocking")
                )
            if name == "overlap":
                references.append(f"scenario_{mode}_pinned_nonblocking")
            if name in {"multi_sync", "small_multi"}:
                references.append(
                    f"scenario_{mode}_"
                    + ("monitor_gpu" if name == "multi_sync" else "small_monitor_gpu")
                )
            if name in {"small_item", "small_multi"}:
                references.extend([f"scenario_{mode}_small_batch", f"scenario_{mode}_loss_item"])
            controls[candidate] = references


    for size in (8 * 512 * 8, 256 * 2**20):
        for direction in ("h2d", "d2h"):
            reference = f"transfer_{direction}_{size}_pageable_blocking"
            for pinned in (False, True):
                for nonblocking in (False, True):
                    name = (
                        f"transfer_{direction}_{size}_"
                        f"{'pinned' if pinned else 'pageable'}_"
                        f"{'nonblocking' if nonblocking else 'blocking'}"
                    )
                    result.append(
                        Config(
                            name,
                            workload="transfer",
                            size=size,
                            transfer_direction=direction,
                            pin_memory=pinned,
                            non_blocking=nonblocking,
                        )
                    )
                    controls[name] = [reference] if name != reference else []

    if args.payload_mb_per_sample:
        payload = int(args.payload_mb_per_sample * 8 * 2**20)
        if payload < 1:
            raise ValueError("Synthetic payload must contain at least one byte")
        for mode, precision, attention in modes:
            for policy, kwargs in {
                "blocking": {},
                "pinned_nonblocking": {"pin_memory": True, "non_blocking": True},
                "overlap": {"pin_memory": True, "non_blocking": True, "overlap_stream": True},
            }.items():
                name = f"stress_{mode}_{policy}"
                result.append(
                    Config(
                        name,
                        precision=precision,
                        attention=attention,
                        payload_bytes=payload,
                        **kwargs,
                    )
                )
                controls[name] = [
                    f"scenario_{mode}_" + ("base" if policy == "blocking" else policy)
                ]
                if policy != "blocking":
                    controls[name].append(f"stress_{mode}_blocking")
                if policy == "overlap":
                    controls[name].append(f"stress_{mode}_pinned_nonblocking")
                if mode != "fp32":
                    controls[name].append(f"stress_fp32_{policy}")
                if mode == "flash":
                    controls[name].append(f"stress_amp_{policy}")
    # Profile overlap separately.

    profiles = {
        "torch": {"baseline"},
        "nsys": {"baseline", "pinned_nonblocking", "overlap_stream"},
    }

    if args.payload_mb_per_sample:
        profiles["nsys"].update({
            "stress_fp32_blocking", "stress_fp32_pinned_nonblocking", "stress_fp32_overlap",
        })

    return result, controls, profiles


def transfer_operation(config, device, tags):
    host = (
        torch.arange(256, dtype=torch.int64)
        .to(torch.uint8)
        .repeat((config.size + 255) // 256)[: config.size]
        .contiguous()
    )
    if config.pin_memory:
        host = host.pin_memory()

    gpu = torch.empty(config.size, dtype=torch.uint8, device=device)
    gpu.copy_(host)
    torch.cuda.synchronize(device)

    if config.transfer_direction == "h2d":
        def operation():
            with tags.scope("transfer/h2d"):
                gpu.copy_(host, non_blocking=config.non_blocking)
            return gpu
    else:
        host.zero_()

        def operation():
            with tags.scope("transfer/d2h"):
                host.copy_(gpu, non_blocking=config.non_blocking)
            return host


    operation()
    torch.cuda.synchronize(device)

    expected = torch.arange(min(256, config.size), dtype=torch.int64).to(torch.uint8)
    actual = (
        gpu[: expected.numel()].cpu()
        if config.transfer_direction == "h2d"
        else host[: expected.numel()]
    )
    torch.testing.assert_close(actual, expected)

    return operation, {
        "description": "Preallocated uint8 host/device copy; allocation excluded",
        "direction": config.transfer_direction,
        "host_pinned": host.is_pinned(),
        "non_blocking": config.non_blocking,
        "flops_per_iteration": 0,
        "algorithm_bytes_per_iteration": config.size,
        "work_units_per_iteration": config.size,
        "work_unit": "bytes",
        "live_gpu_input_output_bytes": config.size,
        "host_buffer_bytes": config.size,
        "bytes_definition": "Payload bytes copied once, not read-plus-write DRAM traffic",
    }


def run_transfer(job, directory):
    return run_device_benchmark(job, directory, transfer_operation)


if __name__ == "__main__":
    sys.exit(
        main(
            "dd_2",
            configurations,
            __file__,
            non_dl_worker=run_transfer,
        )
    )
