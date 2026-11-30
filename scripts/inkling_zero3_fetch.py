"""Keep ZeRO-3 partition padding neutral during Inkling parameter fetches.

DeepSpeed 0.18's single-buffer all-reduce fetch places each parameter at its
unpadded offset, but copies padded shards. A preceding parameter's unused tail
can therefore overlap the next parameter. Zero that tail on every fetch,
including after optimizer steps and checkpoint restoration. Model values and
checkpoint layouts remain unchanged.
"""
from functools import wraps

import torch
import torch.distributed as dist


def install_fetch_padding_guard(model):
    """Install after ``deepspeed.initialize`` for CPU-offloaded Inkling shards.

    This deliberately supports ordinary, unquantized ZeRO-3 partitions only.
    The model's production configuration disables secondary/quantized shards
    and NVMe swapping. Installation is idempotent and does not patch DeepSpeed.
    """
    count = 0
    for parameter in model.parameters():
        if not hasattr(parameter, "ds_tensor"):
            raise ValueError("Install the fetch padding guard after ZeRO-3 initialization")
        if getattr(parameter, "_inkling_fetch_padding_guard", False):
            continue
        original = parameter.all_gather_coalesced

        @wraps(original)
        def gather(parameters, *args, _original=original, **kwargs):
            parameters = list(parameters)
            if kwargs.get("quantize", args[1] if len(args) > 1 else False):
                raise ValueError("Inkling fetch guard does not support quantized fetching")
            # Padding can be overwritten by an optimizer or a loaded checkpoint,
            # so clearing it once during model construction is insufficient.
            with torch.no_grad():
                for current in parameters:
                    shard = current.ds_tensor
                    if current.ds_secondary_tensor is not None or hasattr(shard, "ds_quant_scale"):
                        raise ValueError("Inkling fetch guard requires ordinary unquantized partitions")
                    length = int(shard.ds_numel)
                    if shard.numel() != length:
                        raise ValueError("Inkling fetch guard requires resident CPU/GPU partitions")
                    group_rank = dist.get_rank(current.ds_process_group)
                    valid = max(0, min(length, int(current.ds_numel) - group_rank * length))
                    if valid < length:
                        shard.reshape(-1)[valid:].zero_()
            return _original(parameters, *args, **kwargs)

        parameter.all_gather_coalesced = gather
        parameter._inkling_fetch_padding_guard = True
        count += 1
    return count
