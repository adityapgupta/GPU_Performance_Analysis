#!/usr/bin/env python3

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import datetime as dt
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
MODEL = "openai-community/gpt2"
DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
SUPPORTED_TRANSFORMERS_VERSIONS = {"4.46.3", "4.57.6"}
TOKEN_ALIGNMENT = 32768  # batch 64 * sequence 512
CACHE_FORMAT = 1


@dataclasses.dataclass(frozen=True)
class Config:
    name: str
    batch_size: int = 8
    sequence_length: int = 512
    precision: str = "fp32"
    attention: str = "eager"
    checkpoint: bool = False
    fused_optimizer: bool = False
    foreach_optimizer: bool = False
    tf32: bool = False
    grad_clip_norm: float = 0.0
    workers: int = 0
    persistent_workers: bool = False
    pin_memory: bool = False
    non_blocking: bool = False
    overlap_stream: bool = False
    item_reads: int = 0
    monitor_sync_tensors: bool = False
    sync_multi: bool = False
    payload_bytes: int = 0
    tags: bool = False
    workload: str = "gpt2"
    size: int = 0
    fused_elementwise: bool = False
    tensor_dtype: str = "fp32"
    cuda_graph: bool = False
    transfer_direction: str = "h2d"
    sweep_group: str = ""


BASELINE = Config("baseline")


def saved_config(values):
    values = dict(values)
    if values.pop("probe_steps", 0):
        raise ValueError(
            "Short-probe results cannot be resumed as full training; use a new named output path"
        )

    values.pop("changes_from_fp32_baseline", None)
    return Config(**values)


class UnsupportedConfiguration(RuntimeError):
    pass


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    if not rows:
        return

    keys = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    try:
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def changes(config):
    reference = dataclasses.asdict(BASELINE)
    return {
        key: value
        for key, value in dataclasses.asdict(config).items()
        if key not in {"name", "sweep_group"} and value != reference[key]
    }


def validate_config(config):
    if config.name == "baseline" and config != BASELINE:
        raise ValueError("The baseline configuration must not be modified")
    if config.precision not in {"fp32", "amp_fp16", "amp_bf16"}:
        raise ValueError(f"Unknown precision: {config.precision}")
    if config.attention not in {"eager", "flash"}:
        raise ValueError(f"Unknown attention: {config.attention}")
    if config.attention == "flash" and config.precision == "fp32":
        raise ValueError("FlashAttention requires AMP; an FP32 Flash run is invalid")

    if config.workers < 0 or (config.persistent_workers and config.workers == 0):
        raise ValueError("Persistent workers require workers > 0")
    if config.overlap_stream and not (config.pin_memory and config.non_blocking):
        raise ValueError("Copy-stream overlap requires pinned, nonblocking copies")
    if config.batch_size < 1 or not 2 <= config.sequence_length <= 1024:
        raise ValueError("Invalid GPT-2 batch/sequence shape")
    if TOKEN_ALIGNMENT % (config.batch_size * config.sequence_length):
        raise ValueError("The shape must divide the shared token-budget alignment")

    if config.fused_optimizer and config.foreach_optimizer:
        raise ValueError("Fused and foreach AdamW are separate comparisons")
    if config.sync_multi and not config.monitor_sync_tensors:
        raise ValueError("Multi-sync requires the matching GPU-monitoring control")
    if config.grad_clip_norm < 0:
        raise ValueError("Invalid gradient-clipping norm")

    if config.tensor_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("Unknown tensor benchmark dtype")
    if config.size < 0 or config.payload_bytes < 0:
        raise ValueError("Invalid tensor or transfer-payload size")
    if config.transfer_direction not in {"h2d", "d2h"}:
        raise ValueError("Unknown transfer direction")


class Tags:
    def __init__(self, enabled=False, nvtx=False):
        self.enabled, self.nvtx = enabled, nvtx

    def scope(self, name):
        return self._scope(name) if self.enabled else contextlib.nullcontext()

    @contextlib.contextmanager
    def _scope(self, name):
        with torch.profiler.record_function(name):
            if self.nvtx:
                torch.cuda.nvtx.range_push(name)
            try:
                yield
            finally:
                if self.nvtx:
                    torch.cuda.nvtx.range_pop()

    def wrap_modules(self, model):
        if not self.enabled:
            return

        def wrap(original, label):
            def forward(*args, **kwargs):
                # Close scopes on checkpoint exits.
                with self.scope(label):
                    return original(*args, **kwargs)

            return forward

        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict)):
                continue
            module.forward = wrap(module.forward, f"module/{name or 'gpt2'}")


def check_versions():
    actual = importlib.metadata.version("transformers")
    if actual not in SUPPORTED_TRANSFORMERS_VERSIONS:
        raise RuntimeError(
            f"Unsupported Transformers version {actual}; reviewed versions are "
            f"{', '.join(sorted(SUPPORTED_TRANSFORMERS_VERSIONS))}. "
            "The current target is Transformers 4.57.6 with your existing PyTorch installation."
        )

    version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 6):
        raise RuntimeError("PyTorch >= 2.6 is required; PyTorch 2.14.1 is supported")
    return actual


def model_dtype_kwargs():
    # Old Transformers keyword.

    key = "torch_dtype" if importlib.metadata.version("transformers") == "4.46.3" else "dtype"
    return {key: torch.float32}


def export_profile(profiler, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.profiler.tensorboard_trace_handler(str(directory), worker_name=name, use_gzip=True)(
        profiler
    )

    averages = profiler.key_averages(group_by_input_shape=True)
    (directory / f"{name}.operators.txt").write_text(
        averages.table(sort_by="self_cpu_time_total", row_limit=200)
    )

    write_csv(
        directory / f"{name}.operators.csv",
        [
            {
                "operator": event.key,
                "device_type": str(event.device_type),
                "calls": event.count,
                "self_cpu_time_us": event.self_cpu_time_total,
                "cpu_time_us": event.cpu_time_total,
                "self_device_time_us": getattr(event, "self_device_time_total", None),
                "device_time_us": getattr(event, "device_time_total", None),
                "cpu_memory_bytes": getattr(event, "cpu_memory_usage", None),
                "device_memory_bytes": getattr(event, "device_memory_usage", None),
                "pytorch_reported_flops": getattr(event, "flops", None),
                "input_shapes": str(event.input_shapes),
            }
            for event in averages
        ],
    )
    profiler.export_stacks(str(directory / f"{name}.stacks.txt"), "self_cpu_time_total")


def prepare_assets(args, output, *, tags=None, record_cpu_profile=True, reference_metadata=None):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    transformers_version = check_versions()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    key = hashlib.sha256(
        json.dumps(
            {
                "format": CACHE_FORMAT,
                "model_revision": args.model_revision,
                "dataset_revision": args.dataset_revision,
                "transformers": transformers_version,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    cache = args.cache_dir / f"wikitext2_{key}.pt"
    metadata_path = cache.with_suffix(".json")

    timings = {}
    tags = Tags(True) if tags is None else tags
    start = time.perf_counter()
    cpu_start = time.process_time()
    profile_context = (
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_stack=True, record_shapes=True
        )
        if record_cpu_profile
        else contextlib.nullcontext()
    )


    with profile_context as prof:
        reuse_cache = cache.exists() and metadata_path.exists() and not args.refresh_cache
        if reuse_cache:
            with tags.scope("preprocess/load_token_cache"):
                metadata = json.loads(metadata_path.read_text())
                tokens = torch.load(cache, map_location="cpu", weights_only=True)
            timings["source"] = "existing_token_snapshot"
        else:
            t0 = time.perf_counter()
            c0 = time.process_time()
            with tags.scope("preprocess/load_dataset"):
                dataset = load_dataset(DATASET, DATASET_CONFIG, revision=args.dataset_revision)
            timings["dataset_load_seconds"] = time.perf_counter() - t0
            timings["dataset_load_cpu_seconds"] = time.process_time() - c0
            t0 = time.perf_counter()
            c0 = time.process_time()
            with tags.scope("preprocess/load_tokenizer"):
                tokenizer = AutoTokenizer.from_pretrained(
                    MODEL,
                    revision=args.model_revision,
                    local_files_only=reference_metadata is not None,
                )
            timings["tokenizer_load_seconds"] = time.perf_counter() - t0
            timings["tokenizer_load_cpu_seconds"] = time.process_time() - c0
            tokens, split_info = {}, {}
            for split in ("train", "validation", "test"):
                t0 = time.perf_counter()
                c0 = time.process_time()
                with tags.scope(f"preprocess/{split}/tokenize"):
                    texts = [text for text in dataset[split]["text"] if text.strip()]
                    encoded = []
                    for offset in range(0, len(texts), 512):
                        ids = tokenizer(
                            texts[offset : offset + 512],
                            add_special_tokens=False,
                            truncation=False,
                            return_attention_mask=False,
                        )["input_ids"]
                        encoded.extend(ids)
                tokenize_seconds = time.perf_counter() - t0
                tokenize_cpu_seconds = time.process_time() - c0
                t0 = time.perf_counter()
                c0 = time.process_time()
                with tags.scope(f"preprocess/{split}/flatten_and_tensorize"):
                    flat = [token for line in encoded for token in (*line, tokenizer.eos_token_id)]
                    tokens[split] = torch.tensor(flat, dtype=torch.long)
                split_info[split] = {
                    "tokenize_seconds": tokenize_seconds,
                    "tokenize_cpu_seconds": tokenize_cpu_seconds,
                    "flatten_and_tensorize_seconds": time.perf_counter() - t0,
                    "flatten_and_tensorize_cpu_seconds": time.process_time() - c0,
                    "tokens": tokens[split].numel(),
                    "dataset_fingerprint": dataset[split]._fingerprint,
                    "token_sha256": hashlib.sha256(tokens[split].numpy().tobytes()).hexdigest(),
                }
            metadata = {
                "format": CACHE_FORMAT,
                "dataset": DATASET,
                "dataset_config": DATASET_CONFIG,
                "requested_dataset_revision": args.dataset_revision,
                "requested_model_revision": args.model_revision,
                "split_info": split_info,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "tokenization": "nonempty WikiText lines, no truncation, EOS after each line",
            }
            timings["source"] = "new_token_snapshot"


        if reference_metadata is None:
            t0 = time.perf_counter()
            with tags.scope("preprocess/prefetch_pretrained_weights"):
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL,
                    revision=metadata.get("model_revision", args.model_revision),
                    attn_implementation="eager",
                    use_safetensors=True,
                    **model_dtype_kwargs(),
                )
                metadata["model_revision"] = model.config._commit_hash
                if not metadata["model_revision"]:
                    raise RuntimeError("Could not resolve an immutable pretrained-model revision")
                del model
            timings["prefetch_model_seconds"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            with tags.scope("preprocess/prefetch_pinned_tokenizer"):
                AutoTokenizer.from_pretrained(MODEL, revision=metadata["model_revision"])
            timings["prefetch_pinned_tokenizer_seconds"] = time.perf_counter() - t0
        else:
            metadata["model_revision"] = reference_metadata["model_revision"]
            for split in ("train", "validation", "test"):
                if (
                    metadata["split_info"][split]["token_sha256"]
                    != reference_metadata["split_info"][split]["token_sha256"]
                ):
                    raise RuntimeError(f"{split} tokens differ from the stage reference snapshot")

        if not reuse_cache:
            with tags.scope("preprocess/save_token_cache"):
                temporary = cache.with_suffix(f".{os.getpid()}.tmp")
                torch.save(tokens, temporary)
                temporary.replace(cache)
        dump_json(metadata_path, metadata)


    timings["total_seconds"] = time.perf_counter() - start
    timings["total_cpu_seconds"] = time.process_time() - cpu_start
    timings["cpu_profiler_enabled"] = record_cpu_profile
    timings["tags_enabled"] = tags.enabled
    if prof is not None:
        export_profile(prof, output / "preprocessing_tensorboard", "cpu_preprocessing")
    dump_json(
        output / "preprocessing.json",
        {"timings": timings, "snapshot": metadata, "cache_file": str(cache)},
    )

    available = tokens["train"].numel()
    budget = args.tokens_per_epoch or (available // TOKEN_ALIGNMENT * TOKEN_ALIGNMENT)
    if budget <= 0 or budget % TOKEN_ALIGNMENT or budget > available:
        raise ValueError(
            f"tokens-per-epoch must be a positive multiple of {TOKEN_ALIGNMENT} "
            f"and <= {available} (0 selects the largest aligned full-corpus prefix)"
        )
    return {"path": str(cache), "metadata": metadata, "train_tokens_per_epoch": budget}


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_fp32_math(tf32=False):
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "tf32" if tf32 else "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = False


def setup_device(index, seed, tf32=False):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required; CPU fallback is disabled")
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    if tf32 and torch.cuda.get_device_capability(device)[0] < 8:
        raise UnsupportedConfiguration("TF32 requires an Ampere-or-newer NVIDIA GPU")
    # Don't mix precision APIs.

    set_fp32_math(tf32)
    seed_all(seed)
    torch.empty(1, device=device)  # Create CUDA context.
    torch.cuda.synchronize(device)
    return device


def gpu_identity(device):
    props = torch.cuda.get_device_properties(device)
    raw_uuid = getattr(props, "uuid", None)
    identity = str(raw_uuid) if raw_uuid is not None else ""
    if identity and not identity.startswith(("GPU-", "MIG-")):
        identity = "GPU-" + identity

    if not identity:
        query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
            check=True,
            text=True,
            capture_output=True,
        )
        matches = {
            line.split(",", 1)[1].strip()
            for line in query.stdout.splitlines()
            if line.split(",", 1)[0].strip() == str(os.getpid())
        }
        if len(matches) != 1:
            raise RuntimeError("Cannot identify the CUDA process GPU uniquely for nvidia-smi")
        identity = matches.pop()

    return {
        "uuid": identity,
        "name": props.name,
        "total_memory_bytes": props.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "logical_cuda_device": device.index,
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
    }


class NvidiaSampler:
    def __init__(self, identity, directory, interval_ms):
        self.directory = Path(directory)
        self.phase = "setup"
        self.rows = []
        self.error = None
        self.stderr = (self.directory / "nvidia_smi.stderr.txt").open("w")
        self.command = [
            "nvidia-smi",
            "--id=" + identity,
            "--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
            f"--loop-ms={interval_ms}",
        ]

        self.process = subprocess.Popen(
            self.command, text=True, stdout=subprocess.PIPE, stderr=self.stderr, bufsize=1
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for row in csv.reader(self.process.stdout):
                if len(row) != 7:
                    continue
                self.rows.append(
                    {
                        "host_perf_counter_seconds": time.perf_counter(),
                        "phase": self.phase,
                        "nvidia_timestamp": row[0].strip(),
                        "gpu_uuid": row[1].strip(),
                        "gpu_utilization_percent": row[2].strip(),
                        "memory_utilization_percent": row[3].strip(),
                        "device_memory_used_MiB": row[4].strip(),
                        "device_memory_total_MiB": row[5].strip(),
                        "power_watts": row[6].strip(),
                    }
                )
        except Exception as exc:
            self.error = repr(exc)

    def close(self):
        ended_early = self.process.poll() is not None
        if not ended_early:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)

        self.thread.join(timeout=10)
        self.process.stdout.close()
        self.stderr.close()
        write_csv(self.directory / "gpu_samples.csv", self.rows)

        status = {
            "command": self.command,
            "sample_count": len(self.rows),
            "ended_early": ended_early,
            "reader_error": self.error,
            "meaning": "device-wide nvidia-smi utilization; not occupancy or fraction of peak FLOP/s",
        }
        dump_json(self.directory / "gpu_sampler.json", status)
        if ended_early or self.error:
            raise RuntimeError("nvidia-smi sampler failed; see gpu_sampler.json and stderr")


def environment(device):
    if hasattr(torch.backends, "fp32_precision"):
        precision = {
            "api": "fp32_precision",
            "global": torch.backends.fp32_precision,
            "cuda_matmul": torch.backends.cuda.matmul.fp32_precision,
            "cudnn": torch.backends.cudnn.fp32_precision,
        }
    else:
        precision = {
            "api": "legacy_allow_tf32",
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }

    gpu = gpu_identity(device)

    query = subprocess.run(
        [
            "nvidia-smi",
            "--id=" + gpu["uuid"],
            "--query-gpu=driver_version,pci.bus_id,pstate,clocks.sm,clocks.mem,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
    )

    return {
        "gpu": gpu,
        "nvidia_smi_environment": {
            "fields": [
                "driver_version",
                "pci.bus_id",
                "pstate",
                "clocks.sm",
                "clocks.mem",
                "power.limit",
            ],
            "raw_csv": query.stdout.strip(),
            "exit_code": query.returncode,
            "stderr": query.stderr.strip(),
        },
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "datasets": importlib.metadata.version("datasets"),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu_threads": torch.get_num_threads(),
        "TF32": (
            precision.get("cuda_matmul") == "tf32" or precision.get("cuda_matmul_allow_tf32", False)
        ),
        "fp32_settings": precision,
    }


def attention_context(config, math_only=False):
    if config.attention == "flash":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel([SDPBackend.MATH if math_only else SDPBackend.FLASH_ATTENTION])
    return contextlib.nullcontext()


def autocast_context(config):
    return torch.autocast(
        "cuda",
        enabled=config.precision != "fp32",
        dtype=torch.bfloat16 if config.precision == "amp_bf16" else torch.float16,
    )


def install_flash_causal_adapter():
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    validated = set()
    info = {"policy": "validated_causal_mask_to_sdpa_is_causal", "validated_masks": []}

    def causal_sdpa(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=None,
        is_causal=None,
        **kwargs,
    ):
        q_length, k_length = query.shape[-2], key.shape[-2]
        if (
            module.is_cross_attention
            or q_length < 2
            or q_length != k_length
            or value.shape[-2] != k_length
            or kwargs.get("head_mask") is not None
        ):
            raise RuntimeError("Flash adapter requires full, unpadded causal self-attention blocks")
        if attention_mask is not None:
            if (
                attention_mask.ndim != 4
                or attention_mask.shape[-2:] != (q_length, k_length)
                or attention_mask.shape[0] not in (1, query.shape[0])
                or attention_mask.shape[1] not in (1, query.shape[1])
                or attention_mask.device != query.device
            ):
                raise RuntimeError("Unexpected Flash attention-mask shape or device")
            signature = (tuple(attention_mask.shape), attention_mask.dtype, attention_mask.device)
            if signature not in validated:
                with torch.no_grad():
                    causal = torch.ones(
                        (q_length, k_length), dtype=torch.bool, device=query.device
                    ).tril()
                    if attention_mask.dtype == torch.bool:
                        correct = (attention_mask == causal).all()
                    elif attention_mask.is_floating_point():
                        blocked = torch.isneginf(attention_mask) | (
                            attention_mask <= torch.finfo(attention_mask.dtype).min
                        )
                        correct = torch.where(causal, attention_mask == 0, blocked).all()
                    else:
                        raise RuntimeError("Unsupported Flash attention-mask dtype")
                    if not correct.item():
                        raise RuntimeError(
                            "Refusing to replace a non-causal or padded attention mask"
                        )
                validated.add(signature)
                info["validated_masks"].append(
                    {"shape": list(attention_mask.shape), "dtype": str(attention_mask.dtype)}
                )
        elif is_causal is not True:
            raise RuntimeError("Missing causal mask/flag in Flash attention")
        # Translated masks are causal.
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            None,
            dropout=dropout,
            scaling=scaling,
            is_causal=True,
            **kwargs,
        )


    AttentionInterface.register("sdpa", causal_sdpa)
    return info


def require_device_features(config, device):
    if (
        config.precision == "amp_bf16" or config.tensor_dtype == "bf16"
    ) and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise UnsupportedConfiguration("The selected GPU does not support native BF16")
    if config.attention == "flash" and (
        torch.cuda.get_device_capability(device)[0] < 8
        or not torch.backends.cuda.is_flash_attention_available()
    ):
        raise UnsupportedConfiguration("Native Flash SDPA is unavailable on this GPU/PyTorch build")


def build_model(job, config, device):
    from transformers import AutoModelForCausalLM

    transformers_version = check_versions()
    adapter_info = {"policy": "native"}
    if config.attention == "flash" and transformers_version == "4.57.6":
        adapter_info = install_flash_causal_adapter()
    implementation = "sdpa" if config.attention == "flash" else "eager"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=job["snapshot"]["metadata"]["model_revision"],
        local_files_only=True,
        use_safetensors=True,
        attn_implementation=implementation,
        **model_dtype_kwargs(),
    )

    model.config.use_cache = False
    model.config.output_attentions = False

    expected = (
        "GPT2SdpaAttention"
        if config.attention == "flash" and transformers_version == "4.46.3"
        else "GPT2Attention"
    )
    if model.config._attn_implementation != implementation:
        raise RuntimeError("The model did not select the requested attention dispatcher")
    if any(type(block.attn).__name__ != expected for block in model.transformer.h):
        raise RuntimeError("The model did not select the requested native attention implementation")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("All model master parameters must be FP32")

    model._experiment_attention_info = adapter_info
    if config.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not model.is_gradient_checkpointing:
            raise RuntimeError("Gradient checkpointing was requested but not enabled")
    return model.to(device).train()


def forward_logits(model, ids):
    # Cache assumes input IDs only.

    if ids.ndim != 2 or ids.dtype != torch.long or not 2 <= ids.shape[1] <= 1024:
        raise ValueError("Expected complete 2D int64 token blocks, with sequence length 2..1024")
    return model(input_ids=ids, use_cache=False, output_attentions=False).logits


def lm_loss(logits, ids):
    shifted_logits = logits[:, :-1].contiguous()
    labels = ids[:, 1:].contiguous()
    return F.cross_entropy(shifted_logits.view(-1, shifted_logits.size(-1)), labels.view(-1))


@torch.no_grad()
def check_causality(model, config, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(17)
    x = torch.randint(0, model.config.vocab_size, (2, 64), device=device, generator=generator)
    y = x.clone()
    y[:, 32:] = (y[:, 32:] + 101) % model.config.vocab_size

    with attention_context(config), autocast_context(config):
        first = forward_logits(model, x).float()
        changed = forward_logits(model, y).float()

    tolerance = 1e-5 if config.precision == "fp32" else 2e-3
    torch.testing.assert_close(first[:, :32], changed[:, :32], rtol=tolerance, atol=tolerance)
    suffix_difference = (first[:, 32:] - changed[:, 32:]).abs().max().item()
    if suffix_difference <= 1e-3:
        raise RuntimeError("Causality guard has no positive control: changed suffix has no effect")
    if config.attention == "flash":
        with attention_context(config, math_only=True), autocast_context(config):
            reference = forward_logits(model, x).float()
        torch.testing.assert_close(first, reference, rtol=1e-2, atol=3e-2)

    model.train()
    return {
        "passed": True,
        "prefix_max_abs_difference": (first[:, :32] - changed[:, :32]).abs().max().item(),
        "suffix_max_abs_difference": suffix_difference,
        "causal_semantics_verified": True,
        "mask_policy": model._experiment_attention_info["policy"],
        "flash_vs_math_checked": config.attention == "flash",
    }


def training_flops(model_config, batch_size, sequence_length, checkpoint=False):
    b, s, d, layers = batch_size, sequence_length, model_config.n_embd, model_config.n_layer
    inner = model_config.n_inner or 4 * d
    blocks_forward = layers * (8 * b * s * d * d + 4 * b * s * d * inner + 4 * b * s * s * d)
    head_forward = 2 * b * s * d * model_config.vocab_size
    useful = 3 * (blocks_forward + head_forward)

    return {
        "useful_flops_per_step_estimate": useful,
        "flops_per_step_with_recompute_estimate": useful + (blocks_forward if checkpoint else 0),
    }


class PhaseTimes:
    def __init__(self, tags, detailed):
        self.tags, self.detailed = tags, detailed
        self.pending, self.rows = [], []
        self.step = 0

    @contextlib.contextmanager
    def stage(self, name, stream=None, cuda=True):
        start, end = None, None
        if self.detailed and cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(stream)

        t0 = time.perf_counter()
        with self.tags.scope(name):
            yield
        host_seconds = time.perf_counter() - t0
        if end is not None:
            end.record(stream)

        self.pending.append((self.step, name, host_seconds, start, end))

    def finish(self, epoch):
        for step, name, seconds, start, end in self.pending:
            self.rows.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "phase": name,
                    "host_seconds": seconds,
                    "cuda_event_span_ms": start.elapsed_time(end) if start is not None else "",
                }
            )
        self.pending.clear()


class Feeder:
    def __init__(self, loader, config, device, times):
        self.iterator, self.config, self.device, self.times = iter(loader), config, device, times
        self.compute_stream = torch.cuda.current_stream(device)
        self.copy_stream = torch.cuda.Stream(device=device) if config.overlap_stream else None
        if self.copy_stream is not None:
            self.copy_stream.wait_stream(self.compute_stream)
        self.pending = None
        self.hosts = []
        self.exhausted = False


        self.payload_host = (
            torch.ones(config.payload_bytes, dtype=torch.uint8, pin_memory=config.pin_memory)
            if config.payload_bytes
            else None
        )

    def _issue(self):
        if self.exhausted:
            return

        with self.times.stage("data_wait", cuda=False):
            try:
                host = next(self.iterator)[0]
            except StopIteration:
                self.exhausted = True
                return
        if self.config.pin_memory and not host.is_pinned():
            raise RuntimeError("A pinned-memory configuration received a pageable batch")

        stream = self.copy_stream or self.compute_stream
        stream_context = (
            torch.cuda.stream(stream) if self.copy_stream is not None else contextlib.nullcontext()
        )
        with stream_context, self.times.stage("h2d", stream=stream):
            ids = host.to(self.device, non_blocking=self.config.non_blocking)
            payload = (
                self.payload_host.to(self.device, non_blocking=self.config.non_blocking)
                if self.payload_host is not None
                else None
            )
            ready = None
            if self.config.non_blocking:
                ready = torch.cuda.Event()
                ready.record(stream)

        self.pending = (ids, payload, ready)
        # Keep pinned buffers alive.
        if ready is not None:
            self.hosts = [(h, e) for h, e in self.hosts if not e.query()]
            self.hosts.append((host, ready))

    def acquire(self):
        if self.pending is None:
            self._issue()
        if self.pending is None:
            raise StopIteration

        ids, payload, ready = self.pending
        self.pending = None
        if self.copy_stream is not None:
            with self.times.stage("wait_for_copy", cuda=False):
                self.compute_stream.wait_event(ready)
            ids.record_stream(self.compute_stream)
            if payload is not None:
                payload.record_stream(self.compute_stream)

        return ids, payload

    def prefetch(self):
        if self.copy_stream is not None:
            self._issue()  # Submit after compute.

    def close(self):
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        self.hosts.clear()


        self.iterator = None


def make_loader(blocks, config, seed, training):
    dataset = torch.utils.data.TensorDataset(blocks)
    order_generator = torch.Generator().manual_seed(seed)
    worker_generator = torch.Generator().manual_seed(seed + 10000)
    sampler = (
        torch.utils.data.RandomSampler(dataset, generator=order_generator)
        if training
        else torch.utils.data.SequentialSampler(dataset)
    )

    kwargs = {"num_workers": config.workers if training else 0}
    if kwargs["num_workers"]:
        # CUDA requires spawn.
        kwargs.update(multiprocessing_context="spawn", persistent_workers=config.persistent_workers)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        drop_last=training,
        pin_memory=config.pin_memory,
        generator=worker_generator,
        **kwargs,
    )
    return loader, order_generator


@torch.no_grad()
def evaluate(model, tokens, device, max_tokens, tags, split):
    count = (min(tokens.numel(), max_tokens) if max_tokens else tokens.numel()) // 512 * 512
    if count < 512:
        raise ValueError("Evaluation requires at least one complete 512-token block")
    loader, _ = make_loader(tokens[:count].view(-1, 512), BASELINE, 0, training=False)

    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    targets = 0
    torch.cuda.synchronize(device)
    start = time.perf_counter()

    with tags.scope(f"evaluation/{split}"):
        for (host,) in loader:
            ids = host.to(device, non_blocking=False)
            logits = forward_logits(model, ids)[:, :-1].contiguous()
            labels = ids[:, 1:].contiguous()
            loss_sum += F.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), reduction="sum"
            ).double()
            correct += (logits.argmax(dim=-1) == labels).sum()
            targets += labels.numel()
        torch.cuda.synchronize(device)

    seconds = time.perf_counter() - start
    loss, accurate = float(loss_sum.item()) / targets, int(correct.item())
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite {split} loss")

    return {
        "loss": loss,
        "perplexity": math.exp(loss) if loss < 700 else None,
        "next_token_accuracy": accurate / targets,
        "predicted_tokens": targets,
        "input_tokens": count,
        "seconds": seconds,
        "evaluation_precision": "fp32",
        "attention": "eager",
        "sequence_length": 512,
        "batch_size": 8,
        "discarded_tail_tokens": tokens.numel() - count,
    }


def run_training(job, directory):
    config = Config(**job["config"])
    check_versions()
    device = setup_device(job["device"], job["seed"], config.tf32)
    require_device_features(config, device)

    env = environment(device)
    sampler = NvidiaSampler(env["gpu"]["uuid"], directory, job["sample_ms"])
    tags = Tags(config.tags or job["kind"] != "clean", nvtx=True)

    result = {
        "environment": env,
        "config": dataclasses.asdict(config),
        "kind": job["kind"],
        "seed": job["seed"],
        "lr": job["lr"],
        "weight_decay": job["weight_decay"],
        "snapshot": job["snapshot"],
        "preprocessing_mode": "fresh_per_worker",
        "measurement_scope": "full_training" if job["kind"] == "clean" else "profiling",
        "epochs": [],
        "runtime_tags": tags.enabled,
    }


    start = time.perf_counter()
    try:
        sampler.phase = "preprocessing"
        reference = job["snapshot"]
        preparation_args = argparse.Namespace(
            cache_dir=directory / "token_cache",
            model_revision=reference["metadata"]["model_revision"],
            dataset_revision=reference["metadata"]["requested_dataset_revision"],
            refresh_cache=True,
            tokens_per_epoch=reference["train_tokens_per_epoch"],
        )
        with tags.scope("setup/full_preprocessing"):
            snapshot = prepare_assets(
                preparation_args,
                directory,
                tags=tags,
                record_cpu_profile=job["kind"] == "torch",
                reference_metadata=reference["metadata"],
            )
        result["snapshot"] = snapshot
        result["preprocessing"] = json.loads((directory / "preprocessing.json").read_text())
        sampler.phase = "setup"
        t0 = time.perf_counter()

        with tags.scope("setup/load_cached_tokens"):
            tokens = torch.load(snapshot["path"], map_location="cpu", weights_only=True)
            budget = snapshot["train_tokens_per_epoch"]
            blocks = tokens["train"][:budget].view(-1, config.sequence_length)
            result["loader_input_tokens"] = budget
        result["cached_tokens_load_and_reshape_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()

        with tags.scope("setup/load_model"):
            model = build_model(job, config, device)
            torch.cuda.synchronize(device)
        result["model_load_seconds"] = time.perf_counter() - t0
        result["attention_implementation"] = model.config._attn_implementation
        result["attention_adapter"] = model._experiment_attention_info

        with tags.scope("setup/causal_guard"):
            result["causality_guard"] = check_causality(model, config, device)
        tags.wrap_modules(model)
        loader, order = make_loader(blocks, config, job["seed"], training=True)
        t0 = time.perf_counter()

        sampler.phase = "warmup"

        with tags.scope("warmup"), attention_context(config):
            warm_ids = blocks[: config.batch_size].to(device)
            if job["warmup_steps"] == 0 and config.attention == "flash":
                # Check masks before timing.

                with torch.no_grad(), autocast_context(config):
                    forward_logits(model, warm_ids)
            for _ in range(job["warmup_steps"]):
                model.zero_grad(set_to_none=True)
                with autocast_context(config):
                    warm_loss = lm_loss(forward_logits(model, warm_ids), warm_ids)
                warm_loss.backward()
            model.zero_grad(set_to_none=True)
            del warm_ids
            if job["warmup_steps"]:
                del warm_loss
            torch.cuda.synchronize(device)
        result["warmup_seconds"] = time.perf_counter() - t0
        seed_all(job["seed"])  # Restore dropout RNG.


        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=job["lr"],
            weight_decay=job["weight_decay"],
            foreach=config.foreach_optimizer,
            fused=config.fused_optimizer,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "amp_fp16")
        flops = training_flops(
            model.config, config.batch_size, config.sequence_length, config.checkpoint
        )
        result["flops_definition"] = flops

        detailed = job["kind"] != "clean"
        times = PhaseTimes(tags, detailed)
        prof = None
        if job["kind"] == "torch":
            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    wait=job["profile_wait"],
                    warmup=job["profile_warmup"],
                    active=job["profile_active"],
                    repeat=1,
                ),
                on_trace_ready=lambda p: export_profile(p, directory / "tensorboard", config.name),
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
            )


        epoch_count = job["epochs"] if job["kind"] == "clean" else 1
        for epoch in range(1, epoch_count + 1):
            step_count = job["profile_steps"] if detailed else len(loader)
            if step_count > len(loader):
                raise ValueError("Profiling needs more real batches; increase tokens-per-epoch")

            order.manual_seed(job["seed"] + epoch)
            sampler.phase = f"train_epoch_{epoch}"
            loss_total = torch.zeros((), device=device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            with (
                tags.scope(f"train_epoch_{epoch}"),
                attention_context(config),
                prof if prof is not None else contextlib.nullcontext(),
            ):
                feeder = Feeder(loader, config, device, times)
                for step in range(step_count):
                    times.step = step
                    with tags.scope(f"train_step_{step}"):
                        ids, payload = feeder.acquire()
                        with times.stage("zero_grad", cuda=False):
                            optimizer.zero_grad(set_to_none=True)
                        with times.stage("forward_and_loss"), autocast_context(config):
                            logits = forward_logits(model, ids)
                            loss = lm_loss(logits, ids)
                            if payload is not None:
                                loss = loss + payload[:1024].sum().float() * 0.0
                            sample = (
                                logits[0, 0, :8].detach().clone()
                                if config.monitor_sync_tensors
                                else None
                            )
                            del logits

                        if config.item_reads:
                            with times.stage("deliberate_loss_item", cuda=False):
                                for _ in range(config.item_reads):
                                    loss.detach().item()  # Force host sync.

                        with times.stage("backward"):
                            scaler.scale(loss).backward()

                        norm = None
                        if config.grad_clip_norm or config.monitor_sync_tensors:
                            with times.stage("gradient_norm_and_clipping"):
                                scaler.unscale_(optimizer)
                                if config.grad_clip_norm:
                                    norm = torch.nn.utils.clip_grad_norm_(
                                        model.parameters(), config.grad_clip_norm, foreach=False
                                    )
                                else:
                                    norm = torch.linalg.vector_norm(
                                        torch.stack(
                                            [
                                                parameter.grad.detach().norm()
                                                for parameter in model.parameters()
                                                if parameter.grad is not None
                                            ]
                                        )
                                    )

                        with times.stage("optimizer"):
                            scaler.step(optimizer)
                            scaler.update()

                        if config.sync_multi:
                            with times.stage("deliberate_multi_sync", cuda=False):
                                norm.item()
                                sample.float().cpu()

                        loss_total.add_(loss.detach())
                        del ids, payload, loss, sample, norm
                        if step + 1 < step_count:
                            times.step = step + 1
                            feeder.prefetch()
                            times.step = step
                    if prof is not None:
                        prof.step()
                torch.cuda.synchronize(device)
                with times.stage("data_loader_shutdown", cuda=False):
                    feeder.close()

            end = time.perf_counter()
            seconds = end - t0
            times.finish(epoch)
            average_loss = loss_total.item() / step_count  # After epoch sync.
            if not math.isfinite(average_loss):
                raise RuntimeError("Non-finite training loss")
            actual_tokens = step_count * config.batch_size * config.sequence_length

            row = {
                "epoch": epoch,
                "measurement_scope": result["measurement_scope"],
                "steps": step_count,
                "training_seconds": seconds,
                "wall_ms_per_step": seconds * 1000 / step_count,
                "host_perf_counter_start": t0,
                "host_perf_counter_end": end,
                "input_tokens": actual_tokens,
                "predicted_tokens": step_count * config.batch_size * (config.sequence_length - 1),
                "input_tokens_per_second": actual_tokens / seconds,
                "training_loss": average_loss,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "useful_flops_per_second_estimate": flops["useful_flops_per_step_estimate"]
                * step_count
                / seconds,
                "flops_per_second_with_recompute_estimate": flops[
                    "flops_per_step_with_recompute_estimate"
                ]
                * step_count
                / seconds,
                "grad_scaler_scale": scaler.get_scale(),
            }

            result["epochs"].append(row)
            write_csv(directory / "epochs.csv", result["epochs"])
            print(f"{config.name}: epoch {epoch}, {seconds:.3f} s", flush=True)


        if detailed:
            write_csv(directory / "phase_timings.csv", times.rows)

        if job["kind"] == "clean":
            sampler.phase = "evaluation_setup"


            optimizer.zero_grad(set_to_none=True)
            model.cpu()
            del optimizer, scaler, loader, feeder
            from transformers import AutoModelForCausalLM

            eval_config = copy.deepcopy(model.config)
            evaluator = AutoModelForCausalLM.from_config(
                eval_config, attn_implementation="eager"
            ).float()
            evaluator.load_state_dict(model.state_dict())
            del model
            gc.collect()
            torch.cuda.empty_cache()
            set_fp32_math(False)  # IEEE FP32 evaluation.
            evaluator.to(device)
            tags.wrap_modules(evaluator)
            with torch.no_grad():
                result["evaluation"] = {}
                for split in ("validation", "test"):
                    sampler.phase = f"evaluation_{split}"
                    result["evaluation"][split] = evaluate(
                        evaluator, tokens[split], device, job["eval_tokens"], tags, split
                    )


        result["worker_measured_seconds"] = time.perf_counter() - start
        return result
    finally:
        sampler.close()


@torch.no_grad()
def run_device_benchmark(job, directory, factory):
    config = Config(**job["config"])
    device = setup_device(job["device"], job["seed"], config.tf32)
    require_device_features(config, device)

    env = environment(device)
    sampler = NvidiaSampler(env["gpu"]["uuid"], directory, job["sample_ms"])
    tags = Tags(job["kind"] != "clean", nvtx=True)

    try:
        with tags.scope("setup/benchmark_inputs"):
            operation, info = factory(config, device, tags)
        sampler.phase = "warmup"
        for _ in range(max(3, job["warmup_steps"])):
            output = operation()
        torch.cuda.synchronize(device)

        graph = None
        if config.cuda_graph:
            # Warm plans before capture.

            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    output = operation()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.synchronize(device)
            reference = output.clone()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            output = operation()
            end.record()
            end.synchronize()
            if begin.elapsed_time(end) > job["graph_max_ms"]:
                raise UnsupportedConfiguration("Operation exceeds --graph-max-ms capture limit")
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    static_output = operation()
                graph.replay()
                torch.cuda.synchronize(device)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                raise UnsupportedConfiguration(
                    f"CUDA Graph capture/replay unavailable: {exc}"
                ) from exc
            torch.testing.assert_close(static_output, reference, rtol=1e-5, atol=1e-5)
            del reference, output

            def replay():
                graph.replay()
                return static_output

            measured_operation = replay
        else:
            measured_operation = operation


        torch.cuda.empty_cache()
        sampler.phase = "calibration"
        if job["kind"] == "clean":
            t0 = time.perf_counter()
            for _ in range(job["benchmark_iters"]):
                output = measured_operation()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            iterations = min(
                job["benchmark_max_iters"],
                max(
                    job["benchmark_iters"],
                    math.ceil(
                        job["benchmark_iters"] * job["benchmark_min_seconds"] / max(elapsed, 1e-9)
                    ),
                ),
            )
            repetitions = 3
        else:
            iterations, repetitions = job["profile_steps"], 1

        profiler = None
        if job["kind"] == "torch":
            profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    wait=job["profile_wait"],
                    warmup=job["profile_warmup"],
                    active=job["profile_active"],
                    repeat=1,
                ),
                on_trace_ready=lambda p: export_profile(p, directory / "tensorboard", config.name),
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
            )


        rows = []
        for repeat in range(repetitions):
            sampler.phase = f"benchmark_repeat_{repeat}"
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            with profiler if profiler is not None else contextlib.nullcontext():
                t0 = time.perf_counter()
                begin.record()
                enqueue_start = time.perf_counter()
                with tags.scope("benchmark_measurement"):
                    for _ in range(iterations):
                        with tags.scope("benchmark_operation"):
                            output = measured_operation()
                        if profiler is not None:
                            profiler.step()
                    enqueue_seconds = time.perf_counter() - enqueue_start
                    end.record()
                    torch.cuda.synchronize(device)
                wall_end = time.perf_counter()

            seconds = wall_end - t0
            flops, byte_count = info["flops_per_iteration"], info["algorithm_bytes_per_iteration"]
            rows.append(
                {
                    "repeat": repeat,
                    "iterations": iterations,
                    "wall_seconds": seconds,
                    "host_perf_counter_start": t0,
                    "host_perf_counter_end": wall_end,
                    "wall_ms_per_iteration": seconds * 1000 / iterations,
                    "cuda_event_span_ms_per_iteration": begin.elapsed_time(end) / iterations,
                    "cpu_enqueue_ms_per_iteration": enqueue_seconds * 1000 / iterations,
                    "flops_per_iteration": flops,
                    "flops_per_second": flops * iterations / seconds if flops else None,
                    "algorithm_bytes_per_iteration": byte_count,
                    "algorithm_GB_per_second": byte_count * iterations / seconds / 1e9,
                    "work_units_per_iteration": info["work_units_per_iteration"],
                    "work_unit": info["work_unit"],
                    "work_units_per_second": info["work_units_per_iteration"]
                    * iterations
                    / seconds,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    "cuda_graph": config.cuda_graph,
                }
            )
            write_csv(directory / "benchmark.csv", rows)

        torch.cuda.synchronize(device)

        checksum = output.real.reshape(-1)[:4096].double().sum().item()
        if not math.isfinite(checksum):
            raise RuntimeError("Non-finite non-DL output")

        return {
            "environment": env,
            "config": dataclasses.asdict(config),
            "benchmark_definition": info,
            "measurements": rows,
            "output_real_first_4096_checksum": checksum,
            "iteration_target_is_minimum_not_epoch_count": True,
        }
    finally:
        sampler.close()


def execute_job(job_path, non_dl_worker=None):
    job = json.loads(Path(job_path).read_text())
    directory = Path(job["directory"])
    result = {
        "status": "failed",
        "kind": job["kind"],
        "config": job["config"],
        "primary_reference": job.get("primary_reference", "baseline"),
        "additional_comparison_controls": job.get("additional_comparison_controls", []),
    }

    code = 1
    try:
        if not 1 <= job["epochs"] <= 3:
            raise ValueError("Each training run must use between 1 and 3 epochs")
        job["config"] = dataclasses.asdict(saved_config(job["config"]))
        validate_config(Config(**job["config"]))
        if job["config"]["workload"] == "gpt2":
            result.update(run_training(job, directory))
        elif non_dl_worker is not None:
            result.update(non_dl_worker(job, directory))
        else:
            raise ValueError("This runner does not implement the requested non-DL workload")
        result["status"], code = "ok", 0
    except UnsupportedConfiguration as exc:
        result.update(status="unsupported", error=str(exc))
        code = 2
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="out_of_memory", error=str(exc))
        if torch.cuda.is_initialized():
            result["failure_memory"] = {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        traceback.print_exc()
    except Exception as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()

    dump_json(directory / "summary.json", result)
    return code


def export_nsight_reports(nsys, directory, config, lock_fd=None):
    reports_dir = directory / "native_reports"
    reports_dir.mkdir()
    help_result = subprocess.run([nsys, "stats", "--help"], text=True, capture_output=True)
    supports_filter = "--filter-nvtx" in (help_result.stdout + help_result.stderr)
    common = ("cuda_api_sum", "cuda_api_trace", "cuda_gpu_kern_sum", "cuda_gpu_trace", "nvtx_sum")
    memory = ("cuda_gpu_mem_time_sum", "cuda_gpu_mem_size_sum")
    scopes = [("whole", [], common + memory)]
    if supports_filter:
        nvtx_range = "train_epoch_1" if config.workload == "gpt2" else "benchmark_measurement"


        timed_reports = common + (memory if config.workload in {"gpt2", "transfer"} else ())
        scopes.append(("timed", ["--filter-nvtx", nvtx_range], timed_reports))

    exports = []
    for scope, filter_args, report_names in scopes:
        for report_name in report_names:
            target = reports_dir / f"{scope}_{report_name}.csv"
            errors = reports_dir / f"{scope}_{report_name}.stderr.txt"
            command = [
                nsys,
                "stats",
                "--quiet",
                "--report",
                report_name,
                "--format",
                "csv",
                *filter_args,
                str(directory / "capture.sqlite"),
            ]
            with target.open("w") as stream, errors.open("w") as stderr:
                completed = subprocess.run(
                    command,
                    stdout=stream,
                    stderr=stderr,
                    pass_fds=(lock_fd,) if lock_fd is not None else (),
                )
            exports.append(
                {
                    "scope": scope,
                    "report": report_name,
                    "path": str(target),
                    "command": command,
                    "exit_code": completed.returncode,
                }
            )

    metadata = {
        "training_range_filter_supported": supports_filter,
        "exports": exports,
        "note": "Unmodified native reports. Empty/unavailable reports are logged; "
        "the raw capture and SQLite remain available.",
    }
    dump_json(reports_dir / "index.json", metadata)
    return metadata


def parser_for(stage):
    parser = argparse.ArgumentParser(
        description=(
            "GPT-2/WikiText measurements and the shared engine for the four run.py files.\n"
            "\n"
            "No result interpretation is performed here. Clean runs, annotation runs,\n"
            "PyTorch profiles and Nsight captures are separate, fresh Python processes.\n"
            "All four runners automatically resume completed tasks in the same output path.\n"
            "Interrupted tasks restart from the beginning; completed measurements are retained.\n"
            "Every clean GPT-2 configuration trains full configured epochs and is evaluated.\n"
        )
    )
    parser.add_argument(
        "--output", type=Path,
        help=f"Results directory (default: results/{stage}); automatically resume completed tasks",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "_cache")
    parser.add_argument(
        "--only", help="Comma-separated configuration names; baseline is always included"
    )
    parser.add_argument(
        "--list", action="store_true", help="Print configurations without running experiments"
    )
    parser.add_argument(
        "--epochs", type=int, choices=(1, 2, 3), default=3
    )
    parser.add_argument(
        "--tokens-per-epoch", type=int, default=0,
        help="0 = full aligned training corpus; applies to every training case",
    )
    parser.add_argument(
        "--eval-tokens", type=int, default=0, help="0 = all full 512-token evaluation blocks"
    )

    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--device", type=int, default=0, help="Logical index after CUDA_VISIBLE_DEVICES"
    )

    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tag-repeats", type=int, default=1 if stage == "baseline" else 0)
    parser.add_argument("--skip-torch-profiler", action="store_true")
    parser.add_argument("--nsys", choices=("required", "auto", "off"), default="required")
    parser.add_argument("--profile-wait", type=int, default=2)
    parser.add_argument("--profile-warmup", type=int, default=2)
    parser.add_argument("--profile-active", type=int, default=8)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--refresh-cache", action="store_true")

    parser.add_argument("--benchmark-iters", type=int, default=3)
    parser.add_argument("--benchmark-max-iters", type=int, default=10000)
    parser.add_argument("--benchmark-min-seconds", type=float, default=0.2)
    parser.add_argument("--graph-max-ms", type=float, default=50.0)
    parser.add_argument("--sweep-batch-sizes", default="4,8,16,32,64")
    parser.add_argument(
        "--dense-sweeps",
        action="store_true",
        help="Use all gpu_new non-DL vector/FFT powers of two",
    )
    parser.add_argument(
        "--profile-all",
        action="store_true",
        help="Profile all distinct eligible cases; batch/context/custom-sync comparisons stay clean-only",
    )
    parser.add_argument(
        "--payload-mb-per-sample",
        type=float,
        default=0.0,
        help="DD2 only: add isolated synthetic H2D stress training (MiB/sample)",
    )
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)

    return parser


def read_json_if_valid(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def task_key(row):
    return row["kind"], row["configuration"], int(row["repeat"])


def snapshot_identity(snapshot):
    metadata = snapshot["metadata"]
    return {
        "model_revision": metadata["model_revision"],
        "dataset": metadata["dataset"],
        "dataset_config": metadata["dataset_config"],
        "tokens": {split: info["token_sha256"] for split, info in metadata["split_info"].items()},
        "train_tokens_per_epoch": snapshot["train_tokens_per_epoch"],
    }


def task_signature(job):
    material = {
        key: value
        for key, value in job.items()
        if key not in {"directory", "snapshot", "additional_comparison_controls"}
    }
    material["config"] = dataclasses.asdict(saved_config(job["config"]))
    material["snapshot"] = snapshot_identity(job["snapshot"])
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def task_artifacts_ready(job, directory, status):
    summary = read_json_if_valid(directory / "summary.json")
    if not summary or summary.get("status") != status:
        return False
    if status != "ok":
        return True  # No trace for OOM/unsupported.
    if (
        "config" not in summary
        or dataclasses.asdict(saved_config(summary["config"])) != job["config"]
    ):
        return False
    if not (directory / "gpu_sampler.json").is_file():
        return False
    if job["kind"] == "torch":
        traces = [directory / "tensorboard"]
        if job["config"]["workload"] == "gpt2":
            traces.append(directory / "preprocessing_tensorboard")
        return all(
            any(p.stat().st_size for p in trace.glob("*.pt.trace.json.gz")) for trace in traces
        )
    if job["kind"] == "nsys":
        return all(
            (directory / name).is_file() and (directory / name).stat().st_size
            for name in ("capture.nsys-rep", "capture.sqlite", "native_reports/index.json")
        )
    if job["config"]["workload"] == "gpt2":
        if len(summary.get("epochs", [])) != job["epochs"]:
            return False
        if not summary.get("evaluation"):
            return False
        return (directory / "epochs.csv").is_file()
    return bool(summary.get("measurements")) and (directory / "benchmark.csv").is_file()


def select_profile_tasks(configurations, requested, profile_all=False):
    names = {config.name for config in configurations}
    if isinstance(requested, dict):
        if set(requested) - {"torch", "nsys"}:
            raise ValueError("Unknown profiler in capture plan")
        requested = {kind: set(requested.get(kind, ())) for kind in ("torch", "nsys")}
    else:
        requested = {
            kind: set(names if requested is None else requested) for kind in ("torch", "nsys")
        }
    if any(not targets <= names for targets in requested.values()):
        raise ValueError("A requested profiler configuration is absent")
    plan = {"torch": set(), "nsys": set()}
    seen = {"torch": set(), "nsys": set()}
    for config in configurations:
        if config.workload == "gpt2" and (
            config.batch_size != 8
            or config.sequence_length != 512
            or config.item_reads
            or config.sync_multi
            or config.monitor_sync_tensors
        ):
            continue
        identity = json.dumps(
            {key: value for key, value in dataclasses.asdict(config).items()
             if key not in {"name", "sweep_group"}}, sort_keys=True,
        )
        for kind in plan:
            if (profile_all or config.name in requested[kind]) and identity not in seen[kind]:
                plan[kind].add(config.name)
                seen[kind].add(identity)
    return plan


def main(stage, configurations, script, non_dl_worker=None, controls=None, profile_names=None):
    args = parser_for(stage).parse_args()
    if args.job is not None:
        return execute_job(args.job, non_dl_worker)

    if callable(configurations):
        configurations, controls, profile_names = configurations(args)
    if len({config.name for config in configurations}) != len(configurations):
        raise ValueError("Configuration names must be unique")
    for config in configurations:
        validate_config(config)
    if configurations[0] != BASELINE:
        raise ValueError("Each stage must start with the exact shared baseline")

    controls = controls or {}
    available_names = {config.name for config in configurations}
    earlier = set()
    for config in configurations:
        references = set(controls.get(config.name, []))
        if not references <= earlier:
            raise ValueError(
                f"{config.name} must follow its controls: {sorted(references - earlier)}"
            )
        earlier.add(config.name)

    profile_plan = select_profile_tasks(configurations, profile_names, args.profile_all)
    for candidate, references in controls.items():
        if candidate not in available_names or not set(references) <= available_names:
            raise ValueError("A comparison control is absent from the stage's configurations")


    if args.list:
        print(
            json.dumps(
                [
                    {**dataclasses.asdict(c), "changes_from_fp32_baseline": changes(c),
                     "profile_modes": [kind for kind in ("torch", "nsys")
                                       if c.name in profile_plan[kind]]}
                    for c in configurations
                ],
                indent=2,
            )
        )
        return 0


    if args.only:
        selected = set(args.only.split(",")) | {"baseline"}
        missing = selected - available_names
        if missing:
            raise ValueError(f"Unknown configurations: {sorted(missing)}")

        while True:
            expanded = selected | {
                reference for candidate in selected for reference in controls.get(candidate, [])
            }
            if expanded == selected:
                break
            selected = expanded
        configurations = [c for c in configurations if c.name in selected]


        if isinstance(profile_names, dict):
            requested = {kind: set(targets) & selected for kind, targets in profile_names.items()}
        elif profile_names is None:
            requested = None
        else:
            requested = set(profile_names) & selected
        profile_plan = select_profile_tasks(configurations, requested, args.profile_all)

    if args.epochs < 1 or args.repeats < 1 or args.tag_repeats < 0 or args.warmup_steps < 0:
        raise ValueError("Invalid epoch/repeat/warmup count")
    if args.sample_ms < 100 or args.eval_tokens < 0 or args.tokens_per_epoch < 0:
        raise ValueError("Invalid sampling interval or token count")
    if args.profile_active < 1 or min(args.profile_wait, args.profile_warmup) < 0:
        raise ValueError("Invalid profiler schedule")
    if args.benchmark_iters < 1 or args.benchmark_min_seconds <= 0:
        raise ValueError("Invalid benchmark duration")
    if args.benchmark_max_iters < args.benchmark_iters or args.graph_max_ms <= 0:
        raise ValueError("Invalid benchmark iteration/capture limit")
    if (
        not math.isfinite(args.payload_mb_per_sample)
        or args.payload_mb_per_sample < 0
    ):
        raise ValueError("Invalid payload size")
    if stage != "dd_2" and args.payload_mb_per_sample:
        raise ValueError("Synthetic transfer stress training belongs in dd_2")


    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi is required for raw GPU utilization sampling")
    nsys = shutil.which("nsys")
    if args.nsys == "required" and nsys is None:
        raise RuntimeError(
            "Nsight Systems (nsys) is required; install it on the target machine, "
            "or explicitly choose --nsys off for a partial run"
        )

    output = (args.output or ROOT / "results" / stage).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Children retain the lock.

    with (output / ".run.lock").open("a") as output_lock:
        try:
            fcntl.flock(output_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another runner is using {output}") from exc

        manifest_path = output / "manifest.json"
        previous = read_json_if_valid(manifest_path)
        if manifest_path.exists() and not previous:
            raise ValueError(f"Cannot resume an unreadable manifest: {manifest_path}")
        argument_values = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        operational = {
            "output",
            "cache_dir",
            "only",
            "list",
            "job",
            "repeats",
            "tag_repeats",
            "skip_torch_profiler",
            "nsys",
            "profile_all",
            "dense_sweeps",
            "sweep_batch_sizes",
            "payload_mb_per_sample",
            "refresh_cache",
        }

        software = {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "datasets": importlib.metadata.version("datasets"),
        }
        if previous:
            if previous.get("stage") != stage:
                raise ValueError("This output directory belongs to a different stage")
            for old_config in previous.get("configurations", []):
                saved_config(old_config)
            if previous["snapshot"]["train_tokens_per_epoch"] % TOKEN_ALIGNMENT:
                raise ValueError(
                    "Saved token budget does not align with full batch-64 training; "
                    "use a new named output path"
                )
            differences = [
                key
                for key, value in argument_values.items()
                if key not in operational
                and key in previous["arguments"]
                and previous["arguments"][key] != value
            ]
            if differences:
                raise ValueError(
                    f"Resume settings changed: {', '.join(differences)}. "
                    "Use the original settings or a different output path."
                )
            recorded_software = previous.get("resume_software")
            if not recorded_software:
                old_summary = (
                    read_json_if_valid(output / "clean/baseline/repeat_00/summary.json") or {}
                )
                env = old_summary.get("environment", {})
                recorded_software = {key: env[key] for key in software if key in env}
            if any(software[key] != value for key, value in (recorded_software or {}).items()):
                raise ValueError("Software versions changed; use a different output path")
            if args.refresh_cache:
                raise ValueError(
                    "--refresh-cache cannot replace a resumed experiment's data snapshot"
                )
            snapshot = previous["snapshot"]
            if not Path(snapshot["path"]).is_file():
                preparation_args = copy.copy(args)
                preparation_args.model_revision = snapshot["metadata"]["model_revision"]
                restored = prepare_assets(preparation_args, output)
                if snapshot_identity(restored) != snapshot_identity(snapshot):
                    raise ValueError("Restored data do not match the saved experiment")
                snapshot = restored
        else:
            snapshot = prepare_assets(args, output)

        profile_steps = args.profile_wait + args.profile_warmup + args.profile_active
        if not args.skip_torch_profiler or (args.nsys != "off" and nsys):
            for config in configurations:
                needed = (
                    (not args.skip_torch_profiler and config.name in profile_plan["torch"])
                    or (args.nsys != "off" and nsys and config.name in profile_plan["nsys"])
                )
                if not needed:
                    continue
                if (
                    config.workload == "gpt2"
                    and snapshot["train_tokens_per_epoch"]
                    < (profile_steps * config.batch_size * config.sequence_length)
                ):
                    raise ValueError(
                        f"The token budget is too short to profile {config.name}; "
                        "increase --tokens-per-epoch or reduce the profiler schedule"
                    )

        manifest = {
            "stage": stage,
            "output": str(output),
            "baseline": dataclasses.asdict(BASELINE),
            "arguments": argument_values,
            "configurations": [
                {**dataclasses.asdict(c), "changes_from_fp32_baseline": changes(c)}
                for c in configurations
            ],
            "runs": previous.get("runs", []) if previous else [],
            "resume_software": software,
            "checkpoint_policy": "completed_tasks_with_valid_artifacts",
            "training_protocol": "full_epochs_v1",
            "measurement_only": True,
            "preprocessing_policy": "fresh_per_gpt2_worker_with_reference_token_hash_validation",
            "primary_reference_by_configuration": {
                config.name: "baseline" for config in configurations
            },
            "nsys_available": bool(nsys),
            "additional_comparison_controls": controls,
            "default_profile_configurations": {kind: sorted(targets)
                                               for kind, targets in profile_plan.items()},
            "profile_policy": "diagnostic captures; shape and synchronization comparisons are clean-only",
            "snapshot": snapshot,
        }

        base_job = {
            "snapshot": snapshot,
            "epochs": args.epochs,
            "seed": args.seed,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "device": args.device,
            "eval_tokens": args.eval_tokens,
            "sample_ms": args.sample_ms,
            "warmup_steps": args.warmup_steps,
            "profile_wait": args.profile_wait,
            "profile_warmup": args.profile_warmup,
            "profile_active": args.profile_active,
            "profile_steps": profile_steps,
            "benchmark_iters": args.benchmark_iters,
            "benchmark_min_seconds": args.benchmark_min_seconds,
            "benchmark_max_iters": args.benchmark_max_iters,
            "graph_max_ms": args.graph_max_ms,
            "primary_reference": "baseline",
        }

        if previous:
            prior_configs = {c["name"]: c for c in previous.get("configurations", [])}
            for config in manifest["configurations"]:
                old = prior_configs.get(config["name"])
                if old and dataclasses.asdict(saved_config(old)) != dataclasses.asdict(
                    saved_config(config)
                ):
                    raise ValueError(
                        f"Configuration changed for {config['name']}; use a different output path"
                    )
                prior_configs[config["name"]] = config
            manifest["configurations"] = list(prior_configs.values())
            manifest["additional_comparison_controls"] = {
                **previous.get("additional_comparison_controls", {}),
                **controls,
            }
            manifest["primary_reference_by_configuration"] = {
                **previous.get("primary_reference_by_configuration", {}),
                **manifest["primary_reference_by_configuration"],
            }


        process_rows = [
            {k: v for k, v in entry.items() if k not in {"command", "native_reports"}}
            for entry in manifest["runs"]
        ]
        # Recover CSV-only commits.

        csv_path = output / "process_times.csv"
        if csv_path.is_file():
            known = {task_key(row): row for row in process_rows}
            with csv_path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    try:
                        row["repeat"], row["exit_code"] = int(row["repeat"]), int(row["exit_code"])
                        row["process_wall_seconds"] = float(row["process_wall_seconds"])
                        key = task_key(row)
                    except (KeyError, ValueError, TypeError):
                        continue  # Ignore partial legacy rows.
                    old = known.get(key)
                    if old is None or (row.get("attempt_started_utc") or "") > (
                        old.get("attempt_started_utc") or ""
                    ):
                        process_rows[:] = [
                            saved for saved in process_rows if task_key(saved) != key
                        ]
                        manifest["runs"] = [
                            saved for saved in manifest["runs"] if task_key(saved) != key
                        ]
                        process_rows.append(row)
                        manifest["runs"].append(dict(row))
                        known[key] = row
        dump_json(manifest_path, manifest)
        visited_tasks = set()

        def launch(config, kind, repeat):
            directory = output / kind / config.name / f"repeat_{repeat:02d}"
            job = {
                **base_job,
                "config": dataclasses.asdict(config),
                "kind": kind,
                "repeat": repeat,
                "directory": str(directory),
                "additional_comparison_controls": controls.get(config.name, []),
            }
            job_path = directory / "job.json"
            key = (kind, config.name, repeat)
            visited_tasks.add(key)
            fingerprint = task_signature(job)
            state_path = directory / "task_state.json"

            old_job = read_json_if_valid(job_path)
            checkpoint = read_json_if_valid(state_path)
            row = next((row for row in process_rows if task_key(row) == key), None)
            if old_job and task_signature(old_job) != fingerprint:
                raise ValueError(
                    f"Saved task settings differ for {kind}/{config.name}; "
                    "use the original settings or a different output path"
                )
            if checkpoint and checkpoint.get("signature") != fingerprint:
                raise ValueError(f"Saved checkpoint settings differ for {kind}/{config.name}")

            status = row.get("status") if row else None
            terminal_codes = {"ok": 0, "out_of_memory": 1, "unsupported": 2}
            terminal = status == "ok" or (config.name != "baseline" and status in terminal_codes)
            indexed_completion = (
                not checkpoint
                or checkpoint.get("state") == "COMPLETED"
                or (
                    row
                    and row.get("attempt_started_utc") is not None
                    and row["attempt_started_utc"] == checkpoint.get("attempt_started_utc")
                )
            )
            if (
                old_job
                and row
                and terminal
                and int(row["exit_code"]) == terminal_codes[status]
                and indexed_completion
                and task_artifacts_ready(job, directory, status)
            ):
                dump_json(
                    state_path,
                    {"state": "COMPLETED", "signature": fingerprint, "outcome": status, "row": row},
                )
                print(
                    f"Resuming: skipping completed {stage}/{kind}/{config.name}, repeat {repeat}",
                    flush=True,
                )
                return status
            # A summary isn't proof of completion.

            if (
                checkpoint
                and checkpoint.get("state") == "COMPLETED"
                and task_artifacts_ready(job, directory, checkpoint["outcome"])
            ):
                recovered = checkpoint["row"]
                process_rows[:] = [saved for saved in process_rows if task_key(saved) != key]
                manifest["runs"] = [saved for saved in manifest["runs"] if task_key(saved) != key]
                process_rows.append(recovered)
                manifest["runs"].append(dict(recovered))
                write_csv(csv_path, process_rows)
                dump_json(manifest_path, manifest)
                print(
                    f"Resuming completed {stage}/{kind}/{config.name}, repeat {repeat}", flush=True
                )
                return checkpoint["outcome"]

            if directory.is_symlink():
                raise ValueError(f"Refusing to reset a symlinked task directory: {directory}")
            if directory.exists():
                print(
                    f"Restarting incomplete task {stage}/{kind}/{config.name}, repeat {repeat}",
                    flush=True,
                )
                shutil.rmtree(directory)
            directory.mkdir(parents=True)
            dump_json(job_path, job)
            attempt_started = dt.datetime.now(dt.timezone.utc).isoformat()
            dump_json(
                state_path,
                {
                    "state": "RUNNING",
                    "signature": fingerprint,
                    "attempt_started_utc": attempt_started,
                },
            )


            command = [sys.executable, str(Path(script).resolve()), "--job", str(job_path)]
            if kind == "nsys":
                command = [
                    nsys,
                    "profile",
                    "--trace=cuda,nvtx,osrt",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--force-overwrite=true",
                    *(["--cuda-graph-trace=node"] if config.cuda_graph else []),
                    "--output=" + str(directory / "capture"),
                    *command,
                ]

            print(f"Running {stage}/{kind}/{config.name}, repeat {repeat}", flush=True)
            child_env = os.environ.copy()
            child_env.setdefault("TOKENIZERS_PARALLELISM", "false")
            child_env["PYTHONDONTWRITEBYTECODE"] = "1"
            t0 = time.perf_counter()
            with (directory / "process.log").open("w") as log:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=child_env,
                    pass_fds=(output_lock.fileno(),),
                )

            seconds = time.perf_counter() - t0
            summary_path = directory / "summary.json"
            status = (
                json.loads(summary_path.read_text()).get("status", "failed")
                if summary_path.exists()
                else "failed"
            )
            if completed.returncode != 0 and status == "ok":
                status = "failed"

            artifact_status = "not_requested"
            native_reports = None
            if kind == "nsys" and completed.returncode == 0:
                report = directory / "capture.nsys-rep"
                if not report.exists():
                    artifact_status, status = "missing_nsys_report", "failed"
                else:
                    with (directory / "nsys_export.log").open("w") as log:
                        exported = subprocess.run(
                            [
                                nsys,
                                "export",
                                "--type=sqlite",
                                "--force-overwrite=true",
                                "--output=" + str(directory / "capture.sqlite"),
                                str(report),
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            pass_fds=(output_lock.fileno(),),
                        )
                    export_ok = (
                        exported.returncode == 0 and (directory / "capture.sqlite").is_file()
                    )
                    artifact_status = "sqlite_exported" if export_ok else "sqlite_export_failed"
                    if not export_ok:
                        status = "failed"
                    else:
                        native_reports = export_nsight_reports(
                            nsys, directory, config, output_lock.fileno()
                        )
                        artifact_status = (
                            "sqlite_and_native_reports_exported"
                            if all(report["exit_code"] == 0 for report in native_reports["exports"])
                            else "sqlite_exported_native_reports_partial"
                        )
            if kind == "torch" and status == "ok":
                required_traces = [directory / "tensorboard"]
                if config.workload == "gpt2":
                    required_traces.append(directory / "preprocessing_tensorboard")
                if any(not list(path.glob("*.pt.trace.json.gz")) for path in required_traces):
                    artifact_status, status = "missing_torch_trace", "failed"


            row = {
                "configuration": config.name,
                "attempt_started_utc": attempt_started,
                "kind": kind,
                "repeat": repeat,
                "status": status,
                "process_wall_seconds": seconds,
                "exit_code": completed.returncode,
                "directory": str(directory),
                "artifact_status": artifact_status,
                "primary_reference": job["primary_reference"],
                "preprocessing_mode": "fresh_per_worker"
                if config.workload == "gpt2"
                else "preallocated_host_device_buffers"
                if config.workload == "transfer"
                else "resident_tensors",
                "measurement_scope": ("full_training" if kind == "clean" else "profiling")
                if config.workload == "gpt2" else "non_dl_iterations",
            }
            process_rows[:] = [saved for saved in process_rows if task_key(saved) != key]
            manifest["runs"] = [saved for saved in manifest["runs"] if task_key(saved) != key]
            process_rows.append(row)
            manifest["runs"].append({**row, "command": command, "native_reports": native_reports})
            write_csv(output / "process_times.csv", process_rows)
            dump_json(output / "manifest.json", manifest)

            complete = (
                status in terminal_codes
                and completed.returncode == terminal_codes[status]
                and (status == "ok" or config.name != "baseline")
            )
            dump_json(
                state_path,
                {
                    "state": "COMPLETED" if complete else "FAILED",
                    "signature": fingerprint,
                    "outcome": status,
                    "row": row,
                },
            )
            return status

        # Alternate order to reduce drift.


        baseline_repeats = max(args.repeats, args.tag_repeats)
        for repeat in range(baseline_repeats):
            pair = [BASELINE]
            if repeat < args.tag_repeats:
                pair.append(dataclasses.replace(BASELINE, name="baseline_tags", tags=True))
            if repeat % 2:
                pair.reverse()
            for config in pair:
                status = launch(config, "clean", repeat)
                if config.name == "baseline" and status != "ok":
                    return 1

        sweep_oom = {}
        unsupported_sweeps = set()
        unavailable = set()
        for config in configurations[1:]:
            if config.sweep_group and config.sweep_group in unsupported_sweeps:
                manifest.setdefault("skipped_capacity_points", []).append(
                    {
                        "configuration": config.name,
                        "status": "skipped_unsupported_group",
                        "group": config.sweep_group,
                    }
                )
                unavailable.add(config.name)
                dump_json(output / "manifest.json", manifest)
                continue
            if (
                config.sweep_group in sweep_oom
                and config.batch_size >= sweep_oom[config.sweep_group]
            ):
                manifest.setdefault("skipped_capacity_points", []).append(
                    {
                        "configuration": config.name,
                        "status": "skipped_after_oom",
                        "oom_batch_size": sweep_oom[config.sweep_group],
                        "group": config.sweep_group,
                    }
                )
                unavailable.add(config.name)
                dump_json(output / "manifest.json", manifest)
                continue
            for repeat in range(args.repeats):
                status = launch(config, "clean", repeat)
                if status != "ok":
                    unavailable.add(config.name)
                if status == "out_of_memory" and config.sweep_group:
                    sweep_oom[config.sweep_group] = config.batch_size
                    break
                if status == "unsupported" and config.sweep_group:
                    unsupported_sweeps.add(config.sweep_group)
                    break

        for config in configurations:
            if config.name in unavailable:
                continue
            if not args.skip_torch_profiler and config.name in profile_plan["torch"]:
                launch(config, "torch", 0)
            if args.nsys != "off" and nsys and config.name in profile_plan["nsys"]:
                launch(config, "nsys", 0)

        print(f"Measurements saved to {output}", flush=True)
        return (
            1
            if any(
                row["status"] != "ok"
                and task_key(row) in visited_tasks
                and not (
                    row["configuration"] != "baseline"
                    and row["status"] in {"out_of_memory", "unsupported"}
                )
                for row in process_rows
            )
            else 0
        )


def baseline_configurations(args):
    result = [
        BASELINE,
        Config("batch_16", batch_size=16),
        Config("batch_32", batch_size=32),
        Config("sequence_256", sequence_length=256),
        Config("sequence_1024", sequence_length=1024),
        Config("workers_2", workers=2),
        Config("workers_4", workers=4),
        Config("fused_adamw", fused_optimizer=True),
    ]

    additional = {
        "sequence_128": {"sequence_length": 128},
        "foreach_adamw": {"foreach_optimizer": True},
        "tf32_matmul": {"tf32": True},
        "gradient_clip_1": {"grad_clip_norm": 1.0},
        "persistent_workers_2": {"workers": 2, "persistent_workers": True},
    }
    for name, kwargs in additional.items():
        result.append(Config(name, **kwargs))

    controls = {name: ["baseline"] for name in additional}
    controls["persistent_workers_2"] = ["workers_2"]

    profiles = {
        "torch": {"baseline", "fused_adamw", "foreach_adamw", "workers_4"},
        "nsys": {"baseline", "fused_adamw"},
    }

    return result, controls, profiles


if __name__ == "__main__":
    sys.exit(main("baseline", baseline_configurations, __file__))
