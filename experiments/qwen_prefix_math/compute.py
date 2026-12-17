"""Analytic matrix FLOPs for the pinned Qwen3.5-0.8B text tower and Subject.

Charge two FLOPs per multiply-accumulate. Full attention uses the whole QK
and AV rectangle, including any masked entries. Linear attention uses three
recurrent contractions per token by default. With fallback=True, charge the
local Transformers torch_chunk_gated_delta_rule implementation, including
padding to 64 and extra convolution outputs. These are algorithmic estimates.
Fused kernels can perform different work. Excludes normalization, elementwise
gates, softmax, sampling, optimizer arithmetic, cache copies and memory traffic.
"""

WIDTH = 1024
VOCAB = 248320
FULL = 6
LINEAR = 18
QUERY = 8 * 256
KV = 2 * 256
HEADS = 16
KEY_DIM = VALUE_DIM = 128
KERNEL = 4
CONV = HEADS * (2 * KEY_DIM + VALUE_DIM)

# MACs per token, before context-dependent attention and convolution.
# Full attention projects Q and a gate, K, V and the attention output.
# GatedDeltaNet projects QKV, z, two scalar controls per head and the output.
PROJECT = (
    (FULL + LINEAR) * 3 * WIDTH * 3584
    + FULL * WIDTH * (3 * QUERY + 2 * KV)
    + LINEAR * WIDTH * (CONV + 2 * HEADS * VALUE_DIM + 2 * HEADS)
    + 3 * 32  # MRoPE frequency outer products once per tower call per token
)


def _linear_macs(length, past, fallback):
    # Read memory with k, add the k-delta outer product, read with q.
    recurrent = 3 * KEY_DIM * VALUE_DIM
    conv = CONV * KERNEL
    if not fallback:
        return length * (conv + HEADS * recurrent)
    if past and length == 1:
        # The fallback convolves the saved four positions plus one new token.
        return 2 * conv + HEADS * recurrent
    # The unfused parallel algorithm pads even a short cue to a whole chunk.
    # Five local matrix products, triangular recurrence, three state products.
    c = 64
    chunks = (length + c - 1) // c
    local = c * c * (3 * KEY_DIM + 2 * VALUE_DIM)
    triangular = (c - 1) * c * (2 * c - 1) // 6
    outputs = length + KERNEL - 1 + (KERNEL if past else 0)
    return outputs * conv + chunks * HEADS * (local + triangular + c * recurrent)


def body(batch, length, past=0, *, fallback=False):
    """One frozen body call on new positions only, e.g. Subject.base on anchors."""
    if batch < 1 or length < 1 or past < 0:
        raise ValueError("Invalid batch, length or cache size")
    full = FULL * 2 * QUERY * length * (past + length)
    linear = LINEAR * _linear_macs(length, past, fallback)
    return 2 * batch * (length * PROJECT + full + linear)


def adapter(tokens, rank=16, backward=True):
    """Adapter on cached base states. Include forward even when billing backward."""
    if tokens < 0 or rank < 1:
        raise ValueError("Invalid token count or adapter rank")
    # Two forwards, two weight gradients, one gradient to the low-rank state.
    return 2 * tokens * WIDTH * rank * (5 if backward else 2)


def _readout(tokens, outputs, rank, backward):
    # The tied table is frozen. Backward only forms the hidden-state gradient.
    head = 2 * tokens * WIDTH * outputs
    return adapter(tokens, rank, backward) + head * (2 if backward else 1)


def _validate(batch, steps, choices):
    if batch < 1 or steps < 0 or choices < 0 or choices == 1 or not (steps or choices):
        raise ValueError("Expected nonempty rows and at least one valid draw")


def generate(
    batch, prefix, steps, cue=0, repeats=1, rank=16, choices=4, *, fallback=False
):
    """One generate call. Prefix and cue are lengths, batch is before repetition.

    Set choices=0 for a continuation without a final action. Charge every
    generated row, including any subsequently excluded or unused draws.
    """
    _validate(batch, steps, choices)
    if cue < 0 or (cue and not choices) or repeats < 1:
        raise ValueError("Invalid cue or repetition count")
    total = body(batch, prefix, fallback=fallback)
    rows = batch * repeats
    # The cache branches before the first full vocabulary projection.
    total += _readout(rows * steps, VOCAB, rank, False)
    singles = max(0, steps - 1)
    if singles:
        # Same per-token work with one extra attended key per successive call.
        total += singles * body(rows, 1, prefix, fallback=fallback)
        total += 4 * rows * FULL * QUERY * (singles * (singles - 1) // 2)
    if choices:
        # Qwen consumes the last sampled token together with the forced cue.
        tail = int(steps > 0) + cue
        if tail:
            total += body(rows, tail, prefix + singles, fallback=fallback)
        total += _readout(rows, choices, rank, False)
    return total


def replay(batch, steps, rank=16, choices=4, chunk=128, *, backward=True):
    """One replay on the actual number of scored rows after branching/filtering.

    Cached hidden states remove all body work. Checkpointing recomputes the
    adapted vocabulary logits in backward. The small action head is separate.
    """
    _validate(batch, steps, choices)
    if chunk < 1:
        raise ValueError("Expected a positive replay chunk size")
    tokens = batch * steps
    total = _readout(tokens, VOCAB, rank, backward)
    if backward and tokens > chunk:
        total += _readout(tokens, VOCAB, rank, False)
    if choices:
        total += _readout(batch, choices, rank, backward)
    return total
