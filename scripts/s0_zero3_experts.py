"""Bound Inkling expert backward without changing checkpoint tensor names.

Native eager expert indexing can scatter each expert's backward result into a
new full-size gradient before adding it to an existing accumulator. Inkling's
largest such tensor is 18 GiB. Allocate each complete gradient once, then fill
one expert slice at a time using ordinary PyTorch autograd for the tile's math.
Forward equations and trainable parameter shapes remain the native HF ones.

Frozen expert linear operations also save weight views for input backward.
Those views retain an old 27 GiB gathered buffer after ZeRO-3 partitions the
parameters. Saving the actual Parameters lets PyTorch follow their current
storage when ZeRO-3 regathers them for backward, retaining version checks.
"""

from types import MethodType

import torch
import torch.nn.functional as F


class BoundedExpertGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, indices, routing, gate_up, down, activation):
        output = torch.zeros_like(hidden)
        hits = indices.unique(sorted=True).tolist()
        for expert in hits:
            position, token = torch.where((indices == expert).transpose(0, 1))
            gate, up = F.linear(hidden[token], gate_up[expert]).chunk(2, dim=-1)
            value = F.linear(activation(gate) * up, down[expert])
            output.index_add_(0, token, (value * routing[token, position, None]).to(hidden.dtype))
        ctx.save_for_backward(hidden, indices, routing, gate_up, down)
        ctx.hits, ctx.activation = hits, activation
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        hidden, indices, routing, gate_up, down = ctx.saved_tensors
        needed = ctx.needs_input_grad
        d_hidden = torch.zeros_like(hidden) if needed[0] else None
        d_routing = torch.zeros_like(routing) if needed[2] else None
        d_gate_up = torch.zeros_like(gate_up) if needed[3] else None
        d_down = torch.zeros_like(down) if needed[4] else None
        for expert in reversed(ctx.hits):
            position, token = torch.where((indices == expert).transpose(0, 1))
            with torch.enable_grad():
                # Detached slices avoid SelectBackward allocating full expert
                # gradient tensors. Each tile is an independent small graph.
                inputs = hidden[token].detach().requires_grad_(needed[0])
                weights = routing[token, position].detach().requires_grad_(needed[2])
                first = gate_up[expert].detach().requires_grad_(needed[3])
                second = down[expert].detach().requires_grad_(needed[4])
                gate, up = F.linear(inputs, first).chunk(2, dim=-1)
                value = F.linear(ctx.activation(gate) * up, second) * weights[:, None]
                targets = {name: tensor for name, tensor in (
                    ("hidden", inputs), ("routing", weights), ("gate_up", first), ("down", second),
                ) if tensor.requires_grad}
                gradients = dict(zip(targets, torch.autograd.grad(
                    value, tuple(targets.values()), output_gradient[token], create_graph=False,
                ), strict=True))
            if d_hidden is not None:
                d_hidden.index_add_(0, token, gradients["hidden"])
            if d_routing is not None:
                d_routing[token, position] = gradients["routing"]
            if d_gate_up is not None:
                d_gate_up[expert].copy_(gradients["gate_up"])
            if d_down is not None:
                d_down[expert].copy_(gradients["down"])
            del inputs, weights, first, second, gate, up, value, targets, gradients
        return d_hidden, None, d_routing, d_gate_up, d_down, None


def bounded_expert_forward(module, hidden_states, top_k_index, top_k_weights):
    return BoundedExpertGradients.apply(
        hidden_states, top_k_index, top_k_weights,
        module.gate_up_proj, module.down_proj, module.act_fn,
    )


def install_bounded_expert_gradients(model):
    count = 0
    for module in model.modules():
        if type(module).__name__ == "InklingExperts":
            module.forward = MethodType(bounded_expert_forward, module)
            count += 1
    if not count:
        raise ValueError("No Inkling expert modules found")
    return count
