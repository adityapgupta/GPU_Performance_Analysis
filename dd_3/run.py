#!/usr/bin/env python3

import dataclasses
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
from run import BASELINE, Config, main, run_device_benchmark  # noqa: E402


def configurations(args):
    result = [BASELINE]
    controls = {}

    shapes = [(batch, 512) for batch in (8, 1, 2, 4, 16, 32)]
    shapes += [(8, sequence) for sequence in (128, 256, 1024)]

    for mode, precision, attention in (
        ("fp32", "fp32", "eager"),
        ("amp", "amp_fp16", "eager"),
        ("flash", "amp_fp16", "flash"),
    ):
        for batch, sequence in shapes:
            name = f"dl_{mode}_batch_{batch}_sequence_{sequence}"
            result.append(
                Config(
                    name,
                    batch_size=batch,
                    sequence_length=sequence,
                    precision=precision,
                    attention=attention,
                )
            )
            references = []
            if (batch, sequence) != (8, 512):
                references.append(f"dl_{mode}_batch_8_sequence_512")
            if mode != "fp32":
                references.append(f"dl_fp32_batch_{batch}_sequence_{sequence}")
            if mode == "flash":
                references.append(f"dl_amp_batch_{batch}_sequence_{sequence}")
            controls[name] = references

    for config in list(result[1:]):
        name = config.name + "_fused"
        result.append(dataclasses.replace(config, name=name, fused_optimizer=True))
        suffix = config.name.removeprefix("dl_").split("_batch_", 1)[0]
        references = [config.name]
        if (config.batch_size, config.sequence_length) != (8, 512):
            references.append(f"dl_{suffix}_batch_8_sequence_512_fused")
        if suffix != "fp32":
            references.append(
                f"dl_fp32_batch_{config.batch_size}_sequence_{config.sequence_length}_fused"
            )
        if suffix == "flash":
            references.append(
                f"dl_amp_batch_{config.batch_size}_sequence_{config.sequence_length}_fused"
            )
        controls[name] = references

    ordinary = []
    for size in (128, 256, 512, 1024, 2048, 4096, 8192):
        for dtype in ("fp32", "fp16", "bf16"):
            name = f"matmul_{dtype}_{size}"
            ordinary.append(
                Config(name, workload="matmul", size=size, tensor_dtype=dtype)
            )
            references = [f"matmul_fp32_{size}"] if dtype != "fp32" else []
            if size != 128:
                references.append(f"matmul_{dtype}_128")
            controls[name] = references

    powers = range(10, 28) if args.dense_sweeps else (10, 16, 20, 24, 27)
    for power in powers:
        size = 2**power

        for workload in ("elementwise", "axpy"):
            for fused in (False, True):
                name = f"{workload}_{'fused' if fused else 'separate'}_{size}"
                ordinary.append(
                    Config(name, workload=workload, size=size, fused_elementwise=fused)
                )
                controls[name] = [f"{workload}_separate_{size}"] if fused else []
        name = f"reduction_{size}"
        ordinary.append(Config(name, workload="reduction", size=size))
        controls[name] = ["reduction_1024"] if size != 1024 else []

    fft_powers = range(10, 25) if args.dense_sweeps else (10, 16, 20, 24)
    for power in fft_powers:
        size = 2**power
        name = f"fft_{size}"
        ordinary.append(Config(name, workload="fft", size=size))
        controls[name] = ["fft_1024"] if size != 1024 else []

    for resolution in (32, 64, 128, 256, 512, 1024, 2048):
        name = f"raytrace_{resolution}"
        ordinary.append(Config(name, workload="raytrace", size=resolution))
        controls[name] = ["raytrace_32"] if resolution != 32 else []

    result.extend(ordinary)
    # Each graph has an ordinary control.

    for config in ordinary:
        name = config.name + "_graph"
        result.append(dataclasses.replace(config, name=name, cuda_graph=True))
        controls[name] = [config.name]

    profiles = {
        "torch": {"baseline"},
        "nsys": {
            "baseline",
            "matmul_fp32_1024",
            "axpy_separate_1048576",
            "axpy_fused_1048576",
            "axpy_separate_1048576_graph",
            "reduction_1048576",
            "fft_1048576",
            "raytrace_256",
        },
    }

    return result, controls, profiles


def make_raytrace(config, device, tags):
    spheres, resolution = 16, config.size
    centers = (torch.rand(spheres, 3, device=device) * 2 - 1) * torch.tensor(
        [3.0, 2.0, 1.0], device=device
    )
    centers[:, 2] -= 6.0
    radii = 0.3 + 0.5 * torch.rand(spheres, device=device)
    colors = torch.rand(spheres, 3, device=device)

    light = F.normalize(torch.tensor([0.5, 1.0, 0.8], device=device), dim=0)
    line = torch.linspace(-1.0, 1.0, resolution, device=device)
    yy, xx = torch.meshgrid(line, line, indexing="ij")
    rays = resolution**2
    directions = F.normalize(
        torch.stack(
            [xx.reshape(-1), yy.reshape(-1), -torch.ones(rays, device=device)], dim=-1
        ),
        dim=-1,
    )

    oc_t = (-centers).t().contiguous()
    centers_t = centers.t().contiguous()
    c0 = (centers * centers).sum(-1) - radii * radii
    center_light = centers @ light
    background = torch.tensor([0.05, 0.07, 0.10], device=device)
    infinity = torch.tensor(float("inf"), device=device)
    zero = torch.tensor(0.0, device=device)

    def operation():
        with tags.scope("raytrace/intersect"):
            b = directions @ oc_t
            discriminant = b * b - c0
            distance = -b - discriminant.clamp(min=0).sqrt()
            distance = torch.where(
                (discriminant > 0) & (distance > 1e-3), distance, infinity
            )
            nearest, index = distance.min(dim=1)

        with tags.scope("raytrace/shade"):
            hit = torch.isfinite(nearest)
            point = directions * torch.where(hit, nearest, zero).unsqueeze(1)
            normal = F.normalize(point - centers[index], dim=-1)
            lambert = (normal @ light).clamp(min=0)

        with tags.scope("raytrace/shadow"):
            shadow_b = (point @ light).unsqueeze(1) - center_light
            shadow_c = (
                (point * point).sum(-1).unsqueeze(1) - 2 * (point @ centers_t) + c0
            )
            shadow_disc = shadow_b * shadow_b - shadow_c
            shadow_t = -shadow_b - shadow_disc.clamp(min=0).sqrt()
            occluded = ((shadow_disc > 0) & (shadow_t > 1e-3)).any(dim=1)

        with tags.scope("raytrace/output"):
            shade = 0.1 + 0.9 * lambert * (~occluded)
            return torch.where(
                hit.unsqueeze(1), colors[index] * shade.unsqueeze(1), background
            )

    image = operation()
    if not bool(torch.isfinite(image).all().item()) or not bool(
        ((image >= 0) & (image <= 1)).all().item()
    ):
        raise RuntimeError("Ray tracing produced an invalid image")
    del image

    return operation, {
        "description": "FP32 tensor ray tracer: 16 spheres, primary rays and hard shadows",
        "flops_per_iteration": rays * (28 * spheres + 40),
        "flops_definition": "R*(28*S+40), rough operation-count estimate; not hardware FLOPs",
        "algorithm_bytes_per_iteration": 35 * rays * spheres * 4,
        "bytes_definition": "35 FP32 passes over rays*spheres, rough estimate; not measured DRAM traffic",
        "work_units_per_iteration": rays,
        "work_unit": "rays",
        "spheres": spheres,
        "resolution": resolution,
        "output_dtype": "torch.float32",
        "user_allocates_intermediates_inside_operation": True,
    }


def make_operation(config, device, tags):
    size, workload = config.size, config.workload
    if workload == "raytrace":
        return make_raytrace(config, device, tags)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        config.tensor_dtype
    ]

    if workload == "matmul":
        a = torch.randn(size, size, dtype=dtype, device=device)
        b, output = torch.randn_like(a), torch.empty_like(a)

        def operation():
            with tags.scope("matmul/gemm"):
                torch.mm(a, b, out=output)
            return output

        # Small FP64 check.
        operation()
        reference = a[:4].double() @ b[:, :4].double()
        tolerance = (
            1e-4
            if dtype == torch.float32
            else (0.003 if dtype == torch.float16 else 0.02)
        )
        torch.testing.assert_close(
            output[:4, :4].double(), reference, rtol=tolerance, atol=tolerance
        )

        flops, byte_count, buffers = (
            2 * size**3,
            3 * size**2 * a.element_size(),
            3 * size**2 * a.element_size(),
        )
        unit_count, unit = flops, "FLOPs"
        description = "C=A@B, preallocated output, TF32 disabled; 2*N^3 FLOPs"

    elif workload in {"elementwise", "axpy"}:
        a = torch.randn(size, device=device)
        b, output = torch.randn_like(a), torch.empty_like(a)
        c = torch.randn_like(a) if workload == "elementwise" else None
        temporary = torch.empty_like(a) if not config.fused_elementwise else None

        def operation():
            with tags.scope(
                workload + ("/fused" if config.fused_elementwise else "/separate")
            ):
                if config.fused_elementwise:
                    if c is None:
                        torch.add(b, a, alpha=1.5, out=output)
                    else:
                        torch.addcmul(c, a, b, out=output)
                else:
                    torch.mul(a, 1.5 if c is None else b, out=temporary)
                    torch.add(temporary, b if c is None else c, out=output)
            return output

        operation()
        expected = (
            b[:4096] + a[:4096] * 1.5 if c is None else c[:4096] + a[:4096] * b[:4096]
        )
        torch.testing.assert_close(output[:4096], expected, rtol=1e-5, atol=1e-6)

        reads_writes = (3 if c is None else 4) + (0 if config.fused_elementwise else 2)
        flops, byte_count = 2 * size, reads_writes * size * 4
        buffers = (
            ((3 if c is None else 4) + int(not config.fused_elementwise)) * size * 4
        )
        unit_count, unit = size, "elements"
        description = "y=b+1.5*a (AXPY)" if c is None else "y=c+a*b (FMA)"

    elif workload == "reduction":
        a = torch.randn(size, device=device)
        output = torch.empty((), device=device)

        def operation():
            with tags.scope("reduction/sum"):
                torch.sum(a, dim=0, out=output)
            return output

        flops, byte_count, buffers = size - 1, (size + 1) * 4, (size + 1) * 4
        unit_count, unit, description = (
            size,
            "elements",
            "FP32 sum reduction; N-1 mathematical additions",
        )

    elif workload == "fft":
        a = torch.randn(size, dtype=torch.complex64, device=device)
        output = torch.empty_like(a)

        def operation():
            with tags.scope("fft/complex64"):
                torch.fft.fft(a, out=output)
            return output

        operation()
        restored = torch.fft.ifft(output)
        torch.testing.assert_close(restored[:4096], a[:4096], rtol=1e-4, atol=1e-5)
        del restored
        flops, byte_count, buffers = 5 * size * math.log2(size), 16 * size, 16 * size
        unit_count, unit, description = (
            size,
            "complex_elements",
            "complex64 FFT; 5*N*log2(N) FLOP estimate",
        )
    else:
        raise ValueError(f"Unknown non-DL workload: {workload}")

    return operation, {
        "description": description,
        "output_dtype": str(output.dtype),
        "flops_per_iteration": flops,
        "algorithm_bytes_per_iteration": byte_count,
        "live_gpu_input_output_bytes": buffers,
        "work_units_per_iteration": unit_count,
        "work_unit": unit,
        "bytes_definition": "Algorithmic input/output/intermediate traffic; not measured DRAM bytes",
        "user_allocates_intermediates_inside_operation": False,
        "library_workspaces_in_buffer_count": False,
    }


def run_non_dl(job, directory):
    return run_device_benchmark(job, directory, make_operation)


if __name__ == "__main__":
    sys.exit(main("dd_3", configurations, __file__, non_dl_worker=run_non_dl))
