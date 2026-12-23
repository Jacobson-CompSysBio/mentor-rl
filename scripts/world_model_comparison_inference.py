"""Synchronized greedy inference for resident tensor-parallel comparison models.

Construct the backend on every rank in one replica group. Nonzero ranks enter
``worker_loop()`` while rank zero runs tools/scoring and calls ``generate()``.
Rank zero must call ``close()`` in a finally block. Each replica group has its own
distributed process group, model, KV cache, and sequence of requests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import ROOT


def validate_inference_export(matrix: dict, arm: dict, export_dir: Path, *,
                              tiny: bool = False, diagnostic: bool = False,
                              file_verifier=None) -> dict:
    """Verify immutable inference weights without requiring their own gate result."""
    from scripts.world_model_comparison_handoff import _read_export

    export, digest = _read_export(Path(export_dir), allow_tiny=tiny,
                                  allow_incomplete=diagnostic, file_verifier=file_verifier)
    expected = {"stage": matrix.get("stage", "s0"), "model": arm["model"],
                "mode": arm["mode"], "method_id": arm["method_id"],
                "lora": arm.get("lora"), "tiny_model": tiny}
    for key, value in expected.items():
        if key not in export or export[key] != value:
            raise ValueError(f"Inference export {key} differs from the selected arm")
    spec = matrix["models"][arm["model"]]
    model_path = ROOT / spec["path"]
    model_identity = {key: spec[key] for key in ("config_sha256", "index_sha256")}
    if export.get("model_identity") != model_identity:
        raise ValueError("Inference export base-model identity changed")
    for filename, key in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        if file_sha256(model_path / filename) != spec[key]:
            raise ValueError(f"Inference base-model metadata changed: {filename}")
    tokenizer_hashes = {
        path.name: file_sha256(path) for path in sorted(model_path.iterdir())
        if path.is_file() and (path.name.startswith("tokenizer")
            or path.name in {"chat_template.jinja", "special_tokens_map.json"})
    }
    if not tokenizer_hashes or export.get("tokenizer_hashes") != tokenizer_hashes:
        raise ValueError("Inference native tokenizer identity changed")
    expected_format = "peft" if arm["mode"] == "lora" else "huggingface_full"
    expected_layout = "peft_adapter" if arm["mode"] == "lora" else "native_model_state_dict"
    if export.get("format") != expected_format or export.get("weight_layout") != expected_layout:
        raise ValueError("Inference export format or tensor layout differs from the arm")
    if not isinstance(export.get("run_id"), str) or not export["run_id"]:
        raise ValueError("Inference export lacks its training run identity")
    return {"export": export, "checkpoint_identity_sha256": digest,
            "diagnostic": bool(tiny or diagnostic), "promotion_eligible": not (tiny or diagnostic)}


def _rank_zero_result(function, rank):
    import torch.distributed as dist

    message = [None]
    if rank == 0:
        try:
            message[0] = {"value": function()}
        except Exception as error:
            message[0] = {"error": f"{type(error).__name__}: {error}"}
    if dist.is_initialized():
        dist.broadcast_object_list(message, src=0)
    if "error" in message[0]:
        raise ValueError(message[0]["error"])
    return message[0]["value"]


def validate_distributed_inference_export(matrix, arm, export_dir, *, tiny=False,
                                         diagnostic=False, poll_seconds=5):
    """Hash every export file across the replica, with collective progress.

    Metadata is checked on rank zero before dispatch and again after hashing.
    Hashing runs in a thread so the main thread can keep the process group alive
    and propagate a corrupt/missing shard to every rank, including idle ranks.
    The ordinary single-process validator continues to check every file itself.
    """
    import torch.distributed as dist
    from scripts.world_model_comparison_handoff import _verify_export_files

    if not dist.is_initialized():
        return validate_inference_export(matrix, arm, export_dir, tiny=tiny, diagnostic=diagnostic)
    rank, world = dist.get_rank(), dist.get_world_size()
    path = Path(export_dir)

    def metadata():
        # The distributed phase below owns all file hashes; metadata validation
        # must not first hash the entire multi-terabyte export on rank zero.
        return validate_inference_export(matrix, arm, path, tiny=tiny,
            diagnostic=diagnostic, file_verifier=lambda directory, files: None)

    identity = _rank_zero_result(metadata, rank)
    files = identity["export"]["files"]
    assigned = {name: files[name] for name in sorted(files)[rank::world]}
    started = time.monotonic()
    if rank == 0:
        print(f"Verifying {len(files)} export files across {world} ranks", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_verify_export_files, path, assigned)
        while True:
            status = {"done": future.done(), "error": None}
            if status["done"]:
                error = future.exception()
                if error is not None:
                    status["error"] = f"Rank {rank}: {type(error).__name__}: {error}"
            statuses = [None] * world
            dist.all_gather_object(statuses, status)
            errors = [item["error"] for item in statuses if item["error"]]
            if errors:
                raise ValueError("Export verification failed: " + "; ".join(errors))
            if all(item["done"] for item in statuses):
                break
            time.sleep(poll_seconds)
    checked = _rank_zero_result(metadata, rank)
    if checked != identity:
        raise ValueError("Export metadata changed during distributed verification")
    if rank == 0:
        print(f"Export verification finished in {time.monotonic() - started:.1f}s", flush=True)
    return identity


class GenerationDeadlineExceeded(TimeoutError):
    """A synchronized allocation deadline, not a model-quality failure."""


class SynchronousGreedyDecoder:
    """Cache-preserving, chunked prefill with one authoritative token per step."""

    def __init__(self, model, device, eos_token_ids, *, rank=0, prefill_chunk_size=512):
        if type(prefill_chunk_size) is not int or prefill_chunk_size < 1:
            raise ValueError("Prefill chunk size must be positive")
        self.model, self.device, self.rank = model, device, rank
        self.eos_token_ids = frozenset(eos_token_ids)
        self.prefill_chunk_size = prefill_chunk_size
        # Inkling's initial convolution cache has kernel-width storage. Its
        # native first prefill cannot be shorter than that kernel; subsequent
        # chunks and one-token decode use the populated convolution state.
        self.minimum_prefill = max([1] + [int(module.conv_kernel_size)
            for module in model.modules() if type(module).__name__ == "InklingShortConvolution"])

    def generate_ids(self, input_ids: list[int], max_new_tokens: int, max_total_tokens: int,
                     *, deadline: float | None = None) -> list[int]:
        import torch
        import torch.distributed as dist

        if not input_ids or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Generation needs a nonempty prompt and positive token budget")
        if len(input_ids) < self.minimum_prefill:
            raise ValueError(f"Native convolution prefill requires at least {self.minimum_prefill} prompt tokens")
        if type(max_total_tokens) is not int or max_total_tokens <= len(input_ids):
            raise ValueError("Generation prompt exhausts the context budget")
        limit = min(max_new_tokens, max_total_tokens - len(input_ids))
        cache = None
        output = None
        generated = []

        def forward(ids, start):
            nonlocal cache
            if deadline is not None:
                expired = torch.tensor([int(self.rank == 0 and time.time() >= deadline)],
                                       device=self.device, dtype=torch.int32)
                if dist.is_initialized():
                    dist.broadcast(expired, src=0)
                if expired.item():
                    raise GenerationDeadlineExceeded("Allocation deadline reached; retry the whole trajectory")
            end = start + len(ids)
            result = self.model(
                input_ids=torch.tensor([ids], device=self.device, dtype=torch.long),
                attention_mask=torch.ones((1, end), device=self.device, dtype=torch.long),
                position_ids=torch.arange(start, end, device=self.device).unsqueeze(0),
                past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError("Inference model failed to return its KV cache")
            return result

        with torch.inference_mode():
            chunk_size = max(self.prefill_chunk_size, self.minimum_prefill)
            for start in range(0, len(input_ids), chunk_size):
                output = forward(input_ids[start:start + chunk_size], start)
            for _ in range(limit):
                token = torch.full((1,), -1, device=self.device, dtype=torch.long)
                if self.rank == 0:
                    logits = output.logits[:, -1, :]
                    if hasattr(logits, "to_local"):
                        logits = logits.to_local()
                    if torch.isfinite(logits).all():
                        token[0] = logits.argmax(dim=-1)[0]
                if dist.is_initialized():
                    dist.broadcast(token, src=0)
                selected = int(token.item())
                if selected < 0:
                    raise FloatingPointError("Nonfinite generation logits")
                generated.append(selected)
                if selected in self.eos_token_ids or len(generated) == limit:
                    break
                output = forward([selected], len(input_ids) + len(generated) - 1)
        del cache, output
        return generated


class ComparisonInferenceBackend:
    """One resident tensor-parallel replica serving rank-zero generation RPCs."""

    def __init__(self, matrix: dict, arm: dict, export_dir: Path, *, tiny=False,
                 cpu=False, diagnostic=False, max_total_tokens=8192, prefill_chunk_size=512):
        from scripts.world_model_comparison_runtime import configure_miopen_environment
        self.runtime_environment = configure_miopen_environment()
        import torch
        import torch.distributed as dist
        from transformers import AutoTokenizer, GenerationConfig

        if cpu and not tiny:
            raise ValueError("CPU inference is reserved for explicit tiny diagnostics")
        self.matrix, self.arm, self.export_dir = matrix, arm, Path(export_dir).resolve()
        self.tiny, self.diagnostic = bool(tiny), bool(diagnostic or tiny)
        self.max_total_tokens = max_total_tokens
        self.rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
        if cpu:
            self.device = torch.device("cpu")
        else:
            if not torch.cuda.is_available() or not torch.version.hip:
                raise RuntimeError("Production comparison inference requires ROCm GPUs")
            local_rank = 0 if torch.cuda.device_count() == 1 else local_rank
            torch.cuda.set_device(local_rank)
            self.device = torch.device("cuda", local_rank)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._owns_group = not dist.is_initialized()
        if self._owns_group:
            os.environ["RANK"] = str(self.rank)
            os.environ["WORLD_SIZE"] = str(int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))))
            os.environ["LOCAL_RANK"] = str(local_rank)
            dist.init_process_group("gloo" if cpu else "nccl", timeout=timedelta(minutes=60))
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self._closed = False
        versions = {name: importlib.metadata.version(name) for name in matrix["tested_stack"]}
        for name, version in versions.items():
            if version.split("+", 1)[0] != matrix["tested_stack"][name]:
                raise ValueError(f"Inference stack mismatch: {name} {version}")
        self.identity = validate_distributed_inference_export(
            matrix, arm, self.export_dir, tiny=self.tiny, diagnostic=self.diagnostic)
        spec = matrix["models"][arm["model"]]
        model_path = ROOT / spec["path"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        from scripts.world_model_comparison_tp import load_comparison_tp_model
        self.model = load_comparison_tp_model(matrix, arm, self.export_dir, device=self.device,
                                             rank=self.rank, world_size=self.world_size,
                                             tiny=self.tiny, cpu=cpu)
        self.model.requires_grad_(False)
        self.model.eval()
        routing_policy = matrix["shared_settings"].get("activation_checkpointing_overrides", {}).get(
            arm["model"], matrix["shared_settings"].get("activation_checkpointing"))
        if routing_policy == "reentrant_with_consistent_routing_v3":
            from scripts.moe_consistent_routing import install_consistent_routing
            self.routing_statistics = {}
            install_consistent_routing(self.model, tp_group=dist.group.WORLD, statistics=self.routing_statistics)
        self.model.config.use_cache = True
        self.model.config.get_text_config().use_cache = True
        # Stop tokens belong to the native chat format, so read them from the
        # pinned base model rather than the export. A full fine-tuning export
        # writes a generation_config.json derived from config.json; for GPT-OSS
        # that keeps only <|return|> and drops <|call|>, so decoding would run
        # past every tool call and invent the tool result.
        if self.tiny or not (model_path / "generation_config.json").is_file():
            generation = GenerationConfig.from_model_config(self.model.config)
        else:
            generation = GenerationConfig.from_pretrained(model_path, local_files_only=True)
        eos = generation.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos = [] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
        self.decoder = SynchronousGreedyDecoder(self.model, self.device, eos, rank=self.rank,
                                                prefill_chunk_size=prefill_chunk_size)
        self.last_generation = None
        self.generation_deadline = None

    def _request(self, prompt, max_new_tokens):
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Generation prompt must be a nonempty native transcript")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if self.tiny:
            vocabulary = self.model.config.get_text_config().vocab_size
            ids = [value % vocabulary for value in ids]
        if not ids or len(ids) >= self.max_total_tokens:
            raise ValueError("Generation prompt exhausts the context budget")
        if len(ids) < self.decoder.minimum_prefill:
            raise ValueError(f"Native convolution prefill requires at least {self.decoder.minimum_prefill} prompt tokens")
        return {"command": "generate", "input_ids": ids, "max_new_tokens": max_new_tokens,
                "max_total_tokens": self.max_total_tokens, "deadline": self.generation_deadline}

    def _generate_request(self, request):
        ids = self.decoder.generate_ids(request["input_ids"], request["max_new_tokens"], request["max_total_tokens"],
                                        deadline=request.get("deadline"))
        raw = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        self.last_generation = {"raw_generation": raw, "prompt_tokens": len(request["input_ids"]),
                                "generated_tokens": len(ids)}
        return raw

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        """Generate one native assistant suffix; call only on replica rank zero."""
        if self.rank != 0 or self._closed:
            raise RuntimeError("Only an open rank-zero backend can submit generation")
        # Validate before starting an RPC: workers remain available for close()
        # if the caller supplies an invalid prompt or budget.
        prepared = self._request(prompt, max_new_tokens)
        request = _rank_zero_result(lambda: prepared, self.rank)
        return self._generate_request(request)

    def worker_loop(self):
        """Serve rank-zero requests in exactly the same collective order."""
        if self.rank == 0:
            raise RuntimeError("Replica rank zero runs the trajectory orchestrator")
        try:
            while not self._closed:
                request = _rank_zero_result(lambda: None, self.rank)
                if request["command"] == "close":
                    self._closed = True
                    break
                if request["command"] == "load_export":
                    self._load_export_request(request)
                    continue
                if request["command"] == "memory":
                    self._memory_request()
                    continue
                if request["command"] != "generate":
                    raise ValueError("Unknown generation request")
                try:
                    self._generate_request(request)
                except (FloatingPointError, GenerationDeadlineExceeded):
                    # The decoder broadcasts this failure to every rank. Keep
                    # workers available for rank zero's cleanup/close request.
                    continue
        finally:
            self.close()

    def load_export(self, export_dir):
        """Reload weights while retaining the distributed model and native tokenizer."""
        if self.rank != 0 or self._closed:
            raise RuntimeError("Only an open coordinator can reload a resident replica")
        request = _rank_zero_result(lambda: {"command": "load_export", "export_dir": str(Path(export_dir).resolve())}, self.rank)
        self._load_export_request(request)

    def _load_export_request(self, request):
        from scripts.world_model_comparison_tp import reload_comparison_tp_weights
        path = Path(request["export_dir"])
        identity = validate_distributed_inference_export(
            self.matrix, self.arm, path, tiny=self.tiny, diagnostic=self.diagnostic)
        previous, current = self.identity["export"], identity["export"]
        if current["run_id"] != previous["run_id"] or current["step"] < previous["step"]:
            raise ValueError("Alarm weights must advance within the same training run")
        reload_comparison_tp_weights(self.model, self.arm, path, device=self.device,
                                     rank=self.rank, world_size=self.world_size)
        self.export_dir, self.identity, self.last_generation = path, identity, None

    def _memory_request(self):
        import torch
        import torch.distributed as dist

        result = {"rank": self.rank, "device": str(self.device),
                  "runtime_environment": getattr(self, "runtime_environment", {})}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            result.update(allocated_bytes=torch.cuda.memory_allocated(self.device),
                          reserved_bytes=torch.cuda.memory_reserved(self.device),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                          free_bytes=free, total_bytes=total)
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, result)
        return gathered

    def memory_report(self):
        """Collect per-rank resident/peak memory without ending the worker loop."""
        if self.rank != 0 or self._closed:
            raise RuntimeError("Only an open rank-zero backend can request memory")
        _rank_zero_result(lambda: {"command": "memory"}, self.rank)
        return self._memory_request()

    def close(self):
        import torch.distributed as dist

        if not self._closed and self.rank == 0:
            _rank_zero_result(lambda: {"command": "close"}, self.rank)
        self._closed = True
        if self._owns_group and dist.is_initialized():
            dist.destroy_process_group()


def main():
    """Qualify a short full-size/tiny inference run; never emit a promotion gate."""
    import argparse
    from scripts.world_model_s0_zero3 import load_matrix, select_arm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method-id", required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True, help="An already-rendered native chat prompt.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true", required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--prefill-chunk-size", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The diagnostic output already exists")
    matrix, _ = load_matrix(args.config)
    arm = select_arm(matrix, args.method_id)
    started = time.monotonic()
    backend = ComparisonInferenceBackend(matrix, arm, args.export_dir, tiny=args.tiny,
        cpu=args.cpu, diagnostic=True, max_total_tokens=args.max_total_tokens,
        prefill_chunk_size=args.prefill_chunk_size)
    loaded = time.monotonic()
    try:
        if backend.rank:
            backend.worker_loop()
            return
        prompt = args.prompt_file.read_text()
        backend.generate(prompt, args.max_new_tokens)
        generated = time.monotonic()
        result = {"schema_version": "mentor-rl-comparison-inference-qualification-v1",
                  "diagnostic": True, "promotion_eligible": False, "method_id": arm["method_id"],
                  "model": arm["model"], "mode": arm["mode"], "tiny_model": args.tiny,
                  "checkpoint_identity_sha256": backend.identity["checkpoint_identity_sha256"],
                  "matrix_sha256": file_sha256(args.config), "world_size": backend.world_size,
                  "load_seconds": loaded - started, "generation_seconds": generated - loaded,
                  "generation": backend.last_generation, "memory_per_rank": backend.memory_report()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
