"""Native cached decoding parity and real two-rank request synchronization."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from transformers import AutoConfig

from scripts.world_model_comparison_inference import (
    ComparisonInferenceBackend, GenerationDeadlineExceeded, SynchronousGreedyDecoder,
)
from scripts.world_model_s0_zero3 import ROOT, configure_fine_tuning, export_weights, model_loader, tiny_config


class ScriptedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values,
                use_cache, logits_to_keep):
        self.calls.append((input_ids.tolist(), position_ids.tolist(), attention_mask.shape[1]))
        previous = int(input_ids[0, -1])
        token = {4: 5, 5: 2}.get(previous, 4)
        logits = torch.full((1, 1, 8), -10.0)
        logits[0, 0, token] = 10
        if previous == 7:
            logits.fill_(float("nan"))
        return SimpleNamespace(logits=logits, past_key_values=object())


class FakeTokenizer:
    def encode(self, prompt, *, add_special_tokens):
        assert add_special_tokens is False
        return [7] if prompt == "nonfinite" else [1]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        return " ".join(map(str, ids))

    def save_pretrained(self, path):
        (Path(path) / "tokenizer_config.json").write_text('{"fixture":true}')


class ReloadTokenizer(FakeTokenizer):
    def encode(self, prompt, *, add_special_tokens):
        assert add_special_tokens is False
        return [1, 3, 4, 5, 6, 7]


def _rpc_worker(rank, rendezvous, output):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    backend = ComparisonInferenceBackend.__new__(ComparisonInferenceBackend)
    backend.rank, backend.world_size = rank, 2
    backend._owns_group, backend._closed, backend.tiny = False, False, False
    backend.max_total_tokens = 16
    backend.device = torch.device("cpu")
    backend.tokenizer = FakeTokenizer()
    backend.decoder = SynchronousGreedyDecoder(ScriptedModel(), torch.device("cpu"), [2], rank=rank)
    backend.last_generation = None
    backend.generation_deadline = None
    try:
        if rank:
            backend.worker_loop()
        else:
            try:
                backend.generate("", 3)
            except ValueError:
                pass
            else:
                raise AssertionError("An empty prompt must fail before broadcasting")
            backend.generation_deadline = 0.0
            try:
                backend.generate("expired allocation", 3)
            except GenerationDeadlineExceeded:
                pass
            else:
                raise AssertionError("An expired deadline must fail synchronously")
            if backend.decoder.model.calls or backend.last_generation is not None:
                raise AssertionError("Expired decoding ran a forward pass or recorded a partial generation")
            backend.generation_deadline = None
            try:
                backend.generate("nonfinite", 3)
            except FloatingPointError:
                pass
            else:
                raise AssertionError("Nonfinite logits must fail synchronously")
            first = backend.generate("first native prompt", 8)
            second = backend.generate("second native prompt", 2)
            memory = backend.memory_report()
            Path(output).write_text(json.dumps([first, second, backend.last_generation, memory]))
            backend.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _export_verification_worker(rank, rendezvous, directory):
    import time
    from datetime import timedelta
    import torch.distributed as dist
    from scripts import world_model_comparison_handoff as handoff
    from scripts.world_model_comparison_inference import validate_distributed_inference_export
    from scripts.world_model_s0_comparison import file_sha256

    directory = Path(directory)
    base, export = directory / "base", directory / "export"
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=15))
    try:
        matrix = {"stage": "s0", "models": {"inkling": {
            "path": str(base), "config_sha256": file_sha256(base / "config.json"),
            "index_sha256": file_sha256(base / "model.safetensors.index.json")}}}
        arm = {"model": "inkling", "mode": "full", "method_id": "inkling-s0-full"}
        checked = []
        original = handoff._verify_export_files

        def verify(path, files):
            checked.extend(files)
            if rank:
                time.sleep(.2)  # Other ranks must keep participating after finishing.
            original(path, files)

        outcomes = []
        for scenario in ("valid", "corrupt", "missing"):
            if rank == 0 and scenario == "corrupt":
                (export / "shard-1.bin").write_text("corrupt")
            if rank == 0 and scenario == "missing":
                (export / "shard-1.bin").write_text("weights")
                (export / "shard-2.bin").unlink()
            dist.barrier()
            try:
                with patch.object(handoff, "_verify_export_files", side_effect=verify):
                    result = validate_distributed_inference_export(matrix, arm, export,
                        diagnostic=True, poll_seconds=.01)
                outcomes.append({"scenario": scenario, "run_id": result["export"]["run_id"]})
            except ValueError as error:
                outcomes.append({"scenario": scenario, "error": str(error)})
            dist.barrier()
        (directory / f"verification-rank-{rank}.json").write_text(json.dumps({
            "checked": checked, "outcomes": outcomes}))
    finally:
        dist.destroy_process_group()


def _tp_equivalence_worker(rank, world_size, directory, device_kind="cpu", rendezvous=None,
                           check_reload=False):
    """Also runnable under torchrun/Slurm on GPUs via the module's CLI below."""
    import torch.distributed as dist
    from peft import get_peft_model_state_dict
    from scripts.world_model_comparison_tp import load_comparison_tp_model, partition_model
    from scripts.world_model_s0_comparison import file_sha256

    torch.set_num_threads(1)
    if device_kind == "cpu":
        device, dtype, backend = torch.device("cpu"), torch.float32, "gloo"
    else:
        local = 0 if torch.cuda.device_count() == 1 else int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
        torch.cuda.set_device(local)
        device, dtype, backend = torch.device("cuda", local), torch.bfloat16, "nccl"
    dist.init_process_group(backend, init_method=f"file://{rendezvous}" if rendezvous else "env://",
                            rank=rank, world_size=world_size)
    directory = Path(directory)
    original = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
    report, reload_report = [], []
    try:
        for model_name in ("gpt_oss_120b", "inkling"):
            matrix = copy.deepcopy(original)
            spec = matrix["models"][model_name]
            config = AutoConfig.from_pretrained(ROOT / spec["path"], local_files_only=True)
            config = tiny_config(config, vocab_size=64)
            torch.manual_seed(191)
            base = model_loader(config).from_config(config, dtype=dtype, attn_implementation="eager",
                                                    experts_implementation="eager").eval()
            # Nonzero biases expose accidental replication of GPT's output bias.
            with torch.no_grad():
                for name, param in base.named_parameters():
                    if name.endswith("down_proj_bias"):
                        param.copy_(torch.linspace(0.01, 0.21, param.numel(), dtype=dtype).reshape(param.shape))
            base_path = directory / f"{model_name}-base"
            export_weights(base, FakeTokenizer(), base_path, rank, {"tiny_model": True})
            spec["path"] = str(base_path)
            spec["config_sha256"] = file_sha256(base_path / "config.json")
            spec["index_sha256"] = file_sha256(base_path / "model.safetensors.index.json")
            for mode in ("full", "lora"):
                arm = next(arm for arm in matrix["arms"] if arm["model"] == model_name and arm["mode"] == mode)
                torch.manual_seed(193)
                source = configure_fine_tuning(copy.deepcopy(base), arm).eval().to(device)
                if mode == "lora":
                    for name, param in source.named_parameters():
                        if "lora_B" in name:
                            torch.nn.init.normal_(param, std=0.05)
                export_path = directory / arm["method_id"]
                identity = {"tiny_model": True, "completed_training": False, "step": 1,
                    "run_id": "reload-" + arm["method_id"], "stage": "s0", "model": model_name,
                    "method_id": arm["method_id"], "mode": mode, "lora": arm["lora"],
                    "model_identity": {name: spec[name] for name in ("config_sha256", "index_sha256")},
                    "tokenizer_hashes": {"tokenizer_config.json": file_sha256(base_path / "tokenizer_config.json")}}
                export_weights(source, FakeTokenizer(), export_path, rank, identity)
                ids = torch.tensor([[1, 3, 4, 5, 6, 7]], device=device)
                with torch.no_grad():
                    expected = source(input_ids=ids, use_cache=False).logits.detach().clone()
                    expected_tokens = source.generate(input_ids=ids, max_new_tokens=3, do_sample=False,
                                                      eos_token_id=2, pad_token_id=0, use_cache=True)[0, ids.shape[1]:].tolist()
                for loader in ("partition", "stream"):
                    if loader == "partition":
                        candidate = partition_model(copy.deepcopy(source), device=device, rank=rank, world_size=world_size)
                    else:
                        candidate = load_comparison_tp_model(matrix, arm, export_path, device=device,
                                                             rank=rank, world_size=world_size, tiny=True,
                                                             cpu=device_kind == "cpu")
                    with torch.no_grad():
                        actual = candidate(input_ids=ids, use_cache=False).logits
                    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                    if mode == "lora":
                        expected_adapter = get_peft_model_state_dict(source, save_embedding_layers=False)
                        actual_adapter = get_peft_model_state_dict(candidate, save_embedding_layers=False)
                        if set(expected_adapter) != set(actual_adapter):
                            raise AssertionError("Adapter tensor names changed")
                        for name, value in expected_adapter.items():
                            torch.testing.assert_close(actual_adapter[name], value, atol=0, rtol=0)
                    decoder = SynchronousGreedyDecoder(candidate, device, [2], rank=rank, prefill_chunk_size=4)
                    actual_tokens = decoder.generate_ids(ids[0].tolist(), 3, 32)
                    if actual_tokens != expected_tokens:
                        raise AssertionError(f"{model_name}/{mode}/{loader}: greedy tokens differ")
                    report.append({"model": model_name, "mode": mode, "loader": loader,
                                   "maximum_logit_error": float((actual - expected).abs().max()),
                                   "greedy_tokens": actual_tokens})
                    del candidate, actual
                if check_reload:
                    reload_report.append(_check_resident_reload(matrix, arm, source, export_path,
                        identity, directory, ids, device, rank, world_size, device_kind))
                del source, expected
            del base
        if rank == 0:
            (directory / "tp_equivalence.json").write_text(json.dumps({"device": device_kind,
                "world_size": world_size, "diagnostic_only": True, "checks": report,
                "reload_checks": reload_report}, indent=2))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_resident_reload(matrix, arm, source, initial_export, identity, directory,
                           ids, device, rank, world_size, device_kind):
    """Compare changed exports through direct reload and the real backend RPC."""
    import torch.distributed as dist
    from scripts.world_model_comparison_inference import validate_inference_export
    from scripts.world_model_comparison_tp import load_comparison_tp_model, reload_comparison_tp_weights

    resident = load_comparison_tp_model(matrix, arm, initial_export, device=device, rank=rank,
        world_size=world_size, tiny=True, cpu=device_kind == "cpu")
    pointers = {name: value.data_ptr() for name, value in resident.named_parameters()}
    with torch.no_grad():
        original_logits = resident(input_ids=ids, use_cache=False).logits.clone()
    changed = copy.deepcopy(source)
    exports, expected_tokens, maximum_error = [], None, None
    for step in (2, 3):
        torch.manual_seed(197 + step)
        with torch.no_grad():
            for name, value in changed.named_parameters():
                if arm["mode"] == "full" or "lora_" in name:
                    value.add_(torch.randn_like(value) * 0.025)
        destination = directory / f"{arm['method_id']}-step-{step}"
        export_weights(changed, FakeTokenizer(), destination, rank, dict(identity, step=step))
        exports.append(destination)
        fresh = load_comparison_tp_model(matrix, arm, destination, device=device, rank=rank,
            world_size=world_size, tiny=True, cpu=device_kind == "cpu")
        with torch.no_grad():
            expected = fresh(input_ids=ids, use_cache=False).logits.clone()
            native = changed(input_ids=ids, use_cache=False).logits
        tolerance = 2e-2 if device_kind == "cuda" else 2e-6
        torch.testing.assert_close(expected, native, atol=tolerance, rtol=tolerance)
        if torch.equal(expected, original_logits):
            raise AssertionError("The reload fixture failed to change model predictions")
        decoder = SynchronousGreedyDecoder(fresh, device, [2], rank=rank, prefill_chunk_size=4)
        expected_tokens = decoder.generate_ids(ids[0].tolist(), 3, 32)
        if step == 2:
            reload_comparison_tp_weights(resident, arm, destination, device=device,
                                         rank=rank, world_size=world_size)
            with torch.no_grad():
                actual = resident(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            maximum_error = float((actual - expected).abs().max())
            del actual
        del fresh, expected, native, decoder

    backend = ComparisonInferenceBackend.__new__(ComparisonInferenceBackend)
    backend.rank, backend.world_size, backend.device = rank, world_size, device
    backend._owns_group, backend._closed = False, False
    backend.tiny = backend.diagnostic = True
    backend.matrix, backend.arm = matrix, arm
    backend.model, backend.tokenizer = resident, ReloadTokenizer()
    backend.max_total_tokens, backend.export_dir = 32, exports[0]
    backend.identity = validate_inference_export(matrix, arm, exports[0], tiny=True, diagnostic=True)
    backend.decoder = SynchronousGreedyDecoder(resident, device, [2], rank=rank, prefill_chunk_size=4)
    backend.last_generation = {"stale": True}
    backend.generation_deadline = None
    forwards = []
    hook = resident.register_forward_pre_hook(lambda *_: forwards.append(True))
    try:
        try:
            backend.decoder.generate_ids(ids[0].tolist(), 3, 32, deadline=0.0)
        except GenerationDeadlineExceeded:
            pass
        else:
            raise AssertionError("Every TP rank must observe the expired generation deadline")
        if forwards:
            raise AssertionError("Expired generation invoked the resident model")
    finally:
        hook.remove()
    if rank:
        backend.worker_loop()
    else:
        try:
            backend.load_export(exports[1])
            if backend.last_generation is not None:
                raise AssertionError("Reload retained generation metadata from old weights")
            actual_text = backend.generate("fixed native-token fixture", 3)
            if actual_text != " ".join(map(str, expected_tokens)):
                raise AssertionError("Backend reload greedy output differs from fresh loading")
        finally:
            backend.close()
    dist.barrier()
    if backend.export_dir != exports[1] or backend.identity["export"]["step"] != 3:
        raise AssertionError("Backend reload identity failed to advance on every rank")
    if pointers != {name: value.data_ptr() for name, value in resident.named_parameters()}:
        raise AssertionError("Reload replaced resident parameter storage")
    with torch.no_grad():
        actual = resident(input_ids=ids, use_cache=False).logits
        native = changed(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, native, atol=tolerance, rtol=tolerance)
    return {"model": arm["model"], "mode": arm["mode"], "steps": [1, 2, 3],
        "direct_reload_maximum_logit_error": maximum_error, "backend_reload_greedy_tokens": expected_tokens,
        "compared_to_fresh_load": True, "resident_parameter_storage_preserved": True,
        "backend_identity_advanced_on_all_ranks": True,
        "deadline_stopped_all_ranks_before_forward": True, "generation_succeeded_after_deadline": True}


class ComparisonInferenceTests(unittest.TestCase):
    def test_distributed_export_hashes_cover_every_file_and_propagate_errors(self):
        import torch.multiprocessing as mp
        from scripts.world_model_s0_comparison import file_sha256

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, export = root / "base", root / "export"
            base.mkdir()
            export.mkdir()
            for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
                (base / name).write_text("{}")
            for index in range(5):
                (export / f"shard-{index}.bin").write_text("weights")
            identity = {"stage": "s0", "model": "inkling", "mode": "full",
                "method_id": "inkling-s0-full", "lora": None, "tiny_model": False,
                "completed_training": False, "run_id": "verification-fixture",
                "format": "huggingface_full", "weight_layout": "native_model_state_dict",
                "model_identity": {"config_sha256": file_sha256(base / "config.json"),
                    "index_sha256": file_sha256(base / "model.safetensors.index.json")},
                "tokenizer_hashes": {"tokenizer_config.json": file_sha256(base / "tokenizer_config.json")},
                "files": {path.name: file_sha256(path) for path in export.iterdir()}}
            (export / "comparison_export.json").write_text(json.dumps(identity))
            mp.spawn(_export_verification_worker,
                args=(str(root / "rendezvous"), temporary), nprocs=2, join=True)
            reports = [json.loads((root / f"verification-rank-{rank}.json").read_text()) for rank in range(2)]
            for report in reports:
                self.assertEqual(report["outcomes"][0]["run_id"], "verification-fixture")
                self.assertIn("Rank 1", report["outcomes"][1]["error"])
                self.assertIn("file changed: shard-1.bin", report["outcomes"][1]["error"])
                self.assertIn("inventory changed", report["outcomes"][2]["error"])
            for filename in identity["files"]:
                self.assertEqual(sum(report["checked"].count(filename) for report in reports), 2)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_chunked_cached_greedy_matches_native_generation_for_both_models(self):
        for model_name in ("gpt-oss-120b-bf16", "Inkling-BF16"):
            with self.subTest(model=model_name):
                torch.manual_seed(123)
                config = AutoConfig.from_pretrained(ROOT.parent / "models" / model_name, local_files_only=True)
                config = tiny_config(config, vocab_size=64)
                model = model_loader(config).from_config(config, attn_implementation="eager", experts_implementation="eager").eval()
                ids = [1, 3, 4, 5, 6, 7]
                with torch.no_grad():
                    expected = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=5,
                                              do_sample=False, eos_token_id=2, pad_token_id=0,
                                              use_cache=True)[0, len(ids):].tolist()
                for chunk_size in (2, 64):
                    decoder = SynchronousGreedyDecoder(model, torch.device("cpu"), [2], prefill_chunk_size=chunk_size)
                    self.assertEqual(decoder.generate_ids(ids, 5, 32), expected)

    def test_eos_is_preserved_and_cache_positions_follow_emitted_tokens(self):
        model = ScriptedModel()
        decoder = SynchronousGreedyDecoder(model, torch.device("cpu"), [2])
        self.assertEqual(decoder.generate_ids([1], 8, 16), [4, 5, 2])
        self.assertEqual(model.calls, [([[1]], [[0]], 1), ([[4]], [[1]], 2), ([[5]], [[2]], 3)])

    def test_context_budget_bounds_output_without_truncating_prompt(self):
        model = ScriptedModel()
        decoder = SynchronousGreedyDecoder(model, torch.device("cpu"), [2])
        self.assertEqual(decoder.generate_ids([1, 3], 8, 4), [4, 5])
        self.assertEqual(model.calls[0], ([[1, 3]], [[0, 1]], 2))
        with self.assertRaisesRegex(ValueError, "context budget"):
            decoder.generate_ids([1, 3], 8, 2)
        with self.assertRaises(ValueError):
            decoder.generate_ids([], 8, 16)

    def test_expired_deadline_stops_before_forward_and_next_generation_succeeds(self):
        model = ScriptedModel()
        decoder = SynchronousGreedyDecoder(model, torch.device("cpu"), [2])
        with self.assertRaises(GenerationDeadlineExceeded):
            decoder.generate_ids([1], 8, 16, deadline=0.0)
        self.assertEqual(model.calls, [])
        self.assertEqual(decoder.generate_ids([1], 8, 16), [4, 5, 2])

    def test_two_rank_rpc_runs_multiple_requests_and_closes_after_invalid_input(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            output = str(Path(directory) / "result.json")
            mp.spawn(_rpc_worker, args=(rendezvous, output), nprocs=2, join=True)
            first, second, metrics, memory = json.loads(Path(output).read_text())
            self.assertEqual(first, "4 5 2")
            self.assertEqual(second, "4 5")
            self.assertEqual(metrics, {"raw_generation": "4 5", "prompt_tokens": 1, "generated_tokens": 2})
            self.assertEqual([item["rank"] for item in memory], [0, 1])

    def test_two_rank_partition_and_streamed_exports_match_full_models(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            mp.spawn(_tp_equivalence_worker, args=(2, directory, "cpu", rendezvous, True), nprocs=2, join=True)
            report = json.loads((Path(directory) / "tp_equivalence.json").read_text())
            self.assertEqual(len(report["checks"]), 8)
            self.assertEqual(len(report["reload_checks"]), 4)


if __name__ == "__main__":
    if "--tp-equivalence-dir" in sys.argv or "--tp-reload-dir" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        target = parser.add_mutually_exclusive_group(required=True)
        target.add_argument("--tp-equivalence-dir", type=Path)
        target.add_argument("--tp-reload-dir", type=Path)
        parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        args = parser.parse_args()
        directory = args.tp_reload_dir or args.tp_equivalence_dir
        directory.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
        world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
        _tp_equivalence_worker(rank, world, directory, args.device, check_reload=bool(args.tp_reload_dir))
    else:
        unittest.main()
