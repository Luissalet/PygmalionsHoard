"""Turn texts into vectors with a local embedding model (last-token or mean pooling, normalised).

Arguments (``args.json``): ``model_path``, ``input_path`` (JSONL with ``id`` and ``text``), ``output_path`` (``.npz`` with ``ids`` and
``vectors``), ``max_tokens`` (default 4096), ``batch_tokens`` (default 32768), ``pooling`` (``last`` | ``mean``), ``instruction``, ``device``,
``max_temp`` (rest between batches when the GPU reaches these degrees; 0 = never).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402


def batches(lengths: list[int], batch_tokens: int) -> list[list[int]]:
    """Indices grouped by similar length so that padding is small; every group stays under ``batch_tokens`` once padded."""
    out: list[list[int]] = []
    current: list[int] = []
    for i in sorted(range(len(lengths)), key=lambda k: -lengths[k]):
        if current and lengths[current[0]] * (len(current) + 1) > batch_tokens:
            out.append(current)
            current = []
        current.append(i)
    return out + ([current] if current else [])


def embed(args: dict[str, Any]) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    rows = [json.loads(line) for line in open(args["input_path"], encoding="utf-8") if line.strip()]
    if not rows:
        raise C.WorkerError("No texts were given.")
    device = "cuda" if args.get("device") != "cpu" and torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args["model_path"])
    model = AutoModel.from_pretrained(args["model_path"], dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    limit = int(args.get("max_tokens") or 4096)
    lead = f"Instruct: {args['instruction']}\nQuery: " if args.get("instruction") else ""
    ids = [tok(lead + r["text"], truncation=True, max_length=limit, add_special_tokens=True)["input_ids"] for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    vectors: list[Any] = [None] * len(rows)
    done, cooler = 0, C.Cooler(int(args.get("max_temp") or 0))
    for group in batches([len(x) for x in ids], int(args.get("batch_tokens") or 32768)):
        if C.STOP.is_set():
            raise KeyboardInterrupt
        cooler.rest()
        width = max(len(ids[i]) for i in group)
        tokens = torch.tensor([ids[i] + [pad] * (width - len(ids[i])) for i in group], device=device)
        mask = torch.tensor([[1] * len(ids[i]) + [0] * (width - len(ids[i])) for i in group], device=device)
        with torch.inference_mode():
            hidden = model(input_ids=tokens, attention_mask=mask).last_hidden_state
        if args.get("pooling", "last") == "mean":
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        else:
            pooled = hidden[torch.arange(len(group), device=device), mask.sum(1) - 1]
        pooled = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()
        for i, vector in zip(group, pooled):
            vectors[i] = vector
        done += len(group)
        C.emit("progress", step=done, total=len(rows))
    out = Path(args["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=np.array([str(r["id"]) for r in rows]), vectors=np.stack(vectors).astype("float32"))
    C.emit("result", data={"count": len(rows), "size": int(len(vectors[0])), "path": str(out), "tokens": sum(len(x) for x in ids)})


if __name__ == "__main__":
    sys.exit(C.run_worker(embed))
