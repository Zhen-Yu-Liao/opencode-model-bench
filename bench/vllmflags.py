"""Which vLLM flags change only speed or memory, and which change the answers (and so open a new version)."""
import json

SPEED_FLAGS = {"--max-num-seqs", "--gpu-memory-utilization", "--port", "--host", "--max-num-batched-tokens",
               "--enable-prefix-caching", "--no-enable-prefix-caching", "--swap-space", "--enforce-eager",
               "--tensor-parallel-size", "--disable-log-requests", "--disable-log-stats", "--block-size"}
BOOLEAN_SPEED_FLAGS = {"--enable-prefix-caching", "--no-enable-prefix-caching", "--enforce-eager",
                       "--disable-log-requests", "--disable-log-stats"}
SPECULATIVE = "--speculative-config"
# Speculative decoding with vLLM's rejection sampler keeps the model's own token distribution; only these keys
# leave it so. Anything else (a lossy acceptance method, a threshold) may change the answers.
LOSSLESS_SPEC = {"method", "num_speculative_tokens", "model", "revision", "draft_tensor_parallel_size",
                 "disable_by_batch_size", "prompt_lookup_min", "prompt_lookup_max",
                 "draft_sample_method"}  # how the draft picks its guesses; the target still accepts or rejects each one


def pairs(args):
    """[(flag, value or None, the original items)] so a flag and its value travel together."""
    out, i = [], 0
    while i < len(args):
        name, eq, value = args[i].partition("=")
        if eq or name in BOOLEAN_SPEED_FLAGS or i + 1 == len(args) or args[i + 1].startswith("--"):
            out.append((name, value if eq else None, args[i:i + 1]))
            i += 1
        else:
            out.append((name, args[i + 1], args[i:i + 2]))
            i += 2
    return out


def lossless(value):
    try:
        spec = json.loads(value or "")
    except ValueError:
        return False
    return isinstance(spec, dict) and set(spec) <= LOSSLESS_SPEC


def answer_args(args):
    """The flags that can change the tokens a request produces, in order."""
    kept = []
    for name, value, items in pairs(args):
        if name in SPEED_FLAGS or (name == SPECULATIVE and lossless(value)):
            continue
        kept += items
    return kept


def without_speculation(args):
    return [a for name, _, items in pairs(args) if name != SPECULATIVE for a in items]


def speculative(args):
    return any(name == SPECULATIVE for name, _, _ in pairs(args))
