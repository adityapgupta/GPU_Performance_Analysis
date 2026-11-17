#!/usr/bin/env python3

import sys
from pathlib import Path


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
from run import BASELINE, Config, main  # noqa: E402


def configurations(args):
    result = [
        BASELINE,
        Config("amp_fp16", precision="amp_fp16"),
        Config("amp_bf16", precision="amp_bf16"),
        Config("checkpoint_fp32", checkpoint=True),
        Config("fused_adamw", fused_optimizer=True),
        # Flash needs AMP.


        Config("flash_fp16", precision="amp_fp16", attention="flash"),


        Config("amp_fp16_checkpoint", precision="amp_fp16", checkpoint=True),
        Config("amp_bf16_checkpoint", precision="amp_bf16", checkpoint=True),
        Config(
            "combined_amp_flash_fused",
            precision="amp_fp16",
            attention="flash",
            fused_optimizer=True,
        ),
        Config(
            "combined_amp_flash_checkpoint",
            precision="amp_fp16",
            attention="flash",
            checkpoint=True,
        ),
    ]

    controls = {
        "amp_fp16_checkpoint": ["amp_fp16", "checkpoint_fp32"],
        "amp_bf16_checkpoint": ["amp_bf16", "checkpoint_fp32"],
        "flash_fp16": ["amp_fp16"],
        "combined_amp_flash_fused": ["flash_fp16", "fused_adamw"],
        "combined_amp_flash_checkpoint": ["flash_fp16", "amp_fp16_checkpoint"],
    }


    variants = {
        "base": {},
        "fused": {"fused_optimizer": True},
        "foreach": {"foreach_optimizer": True},
        "batch_16": {"batch_size": 16},
        "sequence_128": {"sequence_length": 128},
        "sequence_256": {"sequence_length": 256},
        "sequence_1024": {"sequence_length": 1024},
        "workers_2": {"workers": 2},
        "workers_4": {"workers": 4},
        "persistent_2": {"workers": 2, "persistent_workers": True},
        "pinned_blocking": {"pin_memory": True},
        "pageable_nonblocking": {"non_blocking": True},
        "pinned_nonblocking": {"pin_memory": True, "non_blocking": True},
        "checkpoint": {"checkpoint": True},
        "combined": {
            "fused_optimizer": True,
            "batch_size": 16,
            "workers": 2,
            "persistent_workers": True,
        },
    }

    for attention in ("eager", "flash"):
        prefix = f"opt_{attention}_"
        for name, kwargs in variants.items():
            candidate = prefix + name
            result.append(
                Config(
                    candidate,
                    precision="amp_fp16",
                    attention=attention,
                    **kwargs,
                )
            )
            references = ["baseline"]
            if name != "base":
                references.append(prefix + "base")
            if attention == "flash":
                references.append("opt_eager_" + name)
            if name == "persistent_2":
                references.append(prefix + "workers_2")
            if name == "pinned_nonblocking":
                references.extend([prefix + "pinned_blocking", prefix + "pageable_nonblocking"])
            if name == "combined":
                references.extend(
                    prefix + setting for setting in ("fused", "batch_16", "persistent_2")
                )
            controls[candidate] = references
    # OOM skips stay within each group.


    sizes = sorted({int(value) for value in args.sweep_batch_sizes.split(",")})
    if not sizes or sizes[0] < 1 or 8 not in sizes:
        raise ValueError("--sweep-batch-sizes requires positive sizes including baseline batch 8")

    groups = [
        ("fp32", "eager", False),
        ("amp_fp16", "eager", False),
        ("amp_bf16", "eager", False),
        ("fp32", "eager", True),
        ("amp_fp16", "eager", True),
        ("amp_bf16", "eager", True),
        ("amp_fp16", "flash", False),
        ("amp_bf16", "flash", False),
        ("amp_fp16", "flash", True),
        ("amp_bf16", "flash", True),
    ]

    points = {}
    for precision, attention, checkpoint in groups:
        group = f"capacity_{precision}_{attention}_ckpt{int(checkpoint)}"
        for batch in sizes:
            config = Config(
                f"{group}_batch_{batch}",
                batch_size=batch,
                precision=precision,
                attention=attention,
                checkpoint=checkpoint,
                sweep_group=group,
            )
            result.append(config)
            points[precision, attention, checkpoint, batch] = config.name

    for (precision, attention, checkpoint, batch), name in points.items():
        references = {"baseline"}
        if precision != "fp32":
            references.add(points["fp32", "eager", False, batch])
        if checkpoint:
            references.add(points[precision, attention, False, batch])
        if attention == "flash":
            references.add(points[precision, "eager", checkpoint, batch])
        controls[name] = sorted(references)


    profiles = {
        "torch": {"baseline", "amp_fp16", "amp_bf16", "checkpoint_fp32", "amp_fp16_checkpoint"},
        "nsys": {"baseline", "amp_fp16", "flash_fp16"},
    }

    return result, controls, profiles


if __name__ == "__main__":
    sys.exit(
        main(
            "dd_1",
            configurations,
            __file__,
        )
    )
