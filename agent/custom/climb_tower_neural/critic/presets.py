"""Deterministic seeds for the live event continuation sampler."""
import hashlib
import json


def canonical_seed(*parts) -> int:
    """Domain-separated seed; never incorporates model IDs or checkpoints."""
    payload = json.dumps(parts, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
