"""Teach the model that chooses the assistant's tools with what was asked of it, and write it back in the format the assistant reads.

It is a small text encoder: a request and the tools it needs end up close together. The run starts from the model in use (``start``: a folder
with ``model.onnx``, ``encoder.json``, ``tokenizer.json`` and ``router.json``) or, the first time, from a public base (``base``: a
transformers folder), whose layers are written into the empty graph that comes with the app. Either way the weights go into the graph as
eight-bit integers, so nothing has to be exported or converted.

Arguments (``args.json``): ``start`` or ``base`` with ``graph``; ``settings`` (the router.json to start from); ``tools`` (JSON list of
``{id, app, text}``), ``lessons`` (JSONL, optionally gzipped: ``{t: [tool ids], a: app, q, c, s}``; no tools means conversation), ``asked``
(JSONL ``{at, text, tools}``, the person's solved requests), ``out``, ``id``, ``epochs``, ``lr``, ``batch``, ``seed``, ``device``, ``max_temp``.

The newest fifth of the person's requests and a slice of the written ones are kept apart and measured before and after. The result says
whether the new model is better; the caller decides.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

PREFIX = "m."                                      # the graph calls the small layers m.<name>; the matrices and the table keep their own name
TABLE = "embeddings.tok_embeddings.weight"
OURS = re.compile(rf"(?:.*\.weight_(?:quantized|scale|zero_point)|{re.escape(TABLE)}_(?:int|row_scale)|{re.escape(PREFIX)}.*\.weight)$")
QUERY_TOKENS, TOOL_TOKENS = 112, 160
SHARPNESS = 0.05
AHEAD, SCREEN = "\n< ", "\n@ "                     # what the assistant puts before the earlier message and before the thing on screen
CONVERSATION = -1
KS = (1, 5, 10)


# ------------------------------------------------------------------------------------------------ the weights inside the graph
def read_weights(model: Any) -> dict[str, Any]:
    """The layers of a graph as float arrays, by the name they have in the encoder."""
    import numpy as np
    from onnx import numpy_helper as nh
    held = {i.name: i for i in model.graph.initializer}
    out: dict[str, Any] = {}
    for name in held:
        if name.endswith("_quantized"):
            layer = name[: -len("_quantized")]
            out[layer] = (nh.to_array(held[name]).astype(np.float32) * nh.to_array(held[f"{layer}_scale"]).astype(np.float32)).T.copy()
        elif name == f"{TABLE}_int":
            out[TABLE] = nh.to_array(held[name]).astype(np.float32) * nh.to_array(held[f"{TABLE}_row_scale"]).astype(np.float32)
        elif name.startswith(PREFIX) and name.endswith(".weight"):
            out[name[len(PREFIX):]] = nh.to_array(held[name]).astype(np.float32)
    return out


def write_weights(model: Any, weights: dict[str, Any]) -> Any:
    """The same graph with these layers: matrices and the table of words as eight-bit integers with one scale per column or row."""
    import numpy as np
    from onnx import numpy_helper as nh
    fresh = []
    for name, value in weights.items():
        value = np.asarray(value, dtype=np.float32)
        if name == TABLE:
            scale = np.maximum(np.abs(value).max(1, keepdims=True) / 127, 1e-9).astype(np.float32)
            fresh += [nh.from_array(np.clip(np.round(value / scale), -127, 127).astype(np.int8), f"{TABLE}_int"), nh.from_array(scale, f"{TABLE}_row_scale")]
        elif value.ndim == 2:
            scale = np.maximum(np.abs(value).max(1) / 127, 1e-9).astype(np.float32)
            fresh += [nh.from_array(np.clip(np.round(value.T / scale), -127, 127).astype(np.int8), f"{name}_quantized"), nh.from_array(scale, f"{name}_scale"),
                      nh.from_array(np.zeros(len(scale), np.int8), f"{name}_zero_point")]
        else:
            fresh.append(nh.from_array(value, PREFIX + name))
    made = {o for n in model.graph.node for o in n.output}
    needed = {x for n in model.graph.node for x in n.input} - made
    names = {i.name for i in fresh}
    missing = sorted(x for x in needed if OURS.match(x) and x not in names) + sorted(names - needed)
    if missing:
        raise C.WorkerError("router_other_shape", missing=", ".join(missing[:4]))
    kept = [i for i in model.graph.initializer if not OURS.match(i.name)]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + fresh)
    return model


# ------------------------------------------------------------------------------------------------ the texts
def rows_of(path: str) -> list[dict[str, Any]]:
    if not path or not Path(path).is_file():
        return []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def as_asked(text: str, before: str = "", app: str = "", item: str = "") -> str:
    """A request with what surrounds it, the way the assistant gives it to the model."""
    out = text.strip()[:700]
    if before:
        out += AHEAD + before.strip()[:200]
    if app or item:
        out += SCREEN + " · ".join(x for x in (app, item[:120]) if x)
    return out


def of_the_tool(text: str) -> list[str]:
    """What a tool nobody has asked for yet teaches: its own name and what it says it does."""
    parts = [p.strip() for p in text.split(" · ")]
    if len(parts) < 3:
        return [text[:160]]
    name, about = parts[1], parts[2]
    first = re.split(r"(?<=[.!?])\s", about, maxsplit=1)[0][:160]
    said = [name, first, f"{name}: {first}"]
    if len(parts) > 3 and " | " in parts[3]:
        said += parts[3].split(" | ")[:6]
    return [s for s in dict.fromkeys(said) if s]


NEIGHBOURS = {"a": "sqz", "e": "wrd", "i": "uo", "o": "ip", "n": "bm", "s": "ad", "r": "et", "t": "ry", "l": "k", "c": "xv", "m": "n", "d": "sf", "u": "yi"}


def hurried(text: str, rng: random.Random) -> str:
    """The same request typed in a hurry on a phone: no accents nor capitals and a slip or two."""
    if rng.random() < 0.8:
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    if rng.random() < 0.8:
        text = text.lower()
    if rng.random() < 0.7:
        text = re.sub(r"[¿¡?!.,;:«»\"]+$|^[¿¡]", "", text).strip() or text
    letters = list(text)
    for _ in range(min(4, sum(rng.random() < 0.04 for _ in text))):
        i = rng.randrange(len(letters))
        if not letters[i].isalpha():
            continue
        kind = rng.random()
        if kind < 0.35 and i + 1 < len(letters) and letters[i + 1].isalpha():
            letters[i], letters[i + 1] = letters[i + 1], letters[i]
        elif kind < 0.65:
            letters[i] = ""
        else:
            letters[i] = rng.choice(NEIGHBOURS.get(letters[i].lower(), letters[i]))
    return "".join(letters) or text


class Lessons:
    """Every row to learn from, ``(tools, text, context, style)``, and the ones kept apart."""

    def __init__(self, tools: list[dict[str, Any]], lessons: Iterable[dict[str, Any]], asked: list[dict[str, Any]], seed: int):
        self.tools = tools
        self._at = {t["id"]: i for i, t in enumerate(tools)}
        self._named: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
        for i, t in enumerate(tools):
            self._named[(t["app"], t["id"].rsplit("__", 1)[-1])].append(i)
        rng = random.Random(seed)
        written, talk = [], []
        for r in lessons:
            wanted = r.get("t") or []
            found = self.places(wanted, r.get("a") or "")
            if not wanted:
                talk.append(((CONVERSATION,), r["q"], None, "talk"))
            elif found:
                written.append((found, r["q"], r.get("c"), r.get("s") or ""))
        rng.shuffle(written)
        rng.shuffle(talk)
        solved = [(self.places(r["tools"], ""), str(r["text"]), None, "asked") for r in sorted(asked, key=lambda r: str(r.get("at") or "")) if len(str(r.get("text") or "")) > 2]
        solved = [r for r in solved if r[0]]
        newest = len(solved) // 5 if len(solved) >= 25 else 0
        apart, apart_talk = min(2000, len(written) // 20), min(500, len(talk) // 10)
        self.kept = {"asked": solved[len(solved) - newest:], "written": written[:apart], "talk": talk[:apart_talk]}
        self.asked, self.written, self.talk = solved[: len(solved) - newest], written[apart:], talk[apart_talk:]
        known = {i for r in self.written for i in r[0]}
        self.alone = [((i,), said, None, "own") for i, t in enumerate(tools) if i not in known for said in of_the_tool(t["text"])]

    def places(self, wanted: Iterable[str], app: str) -> tuple[int, ...]:
        out: list[int] = []
        for name in wanted:
            i = self._at.get(name)
            if i is None and app:                          # the same app connected again gets another id
                same = self._named.get((app, str(name).rsplit("__", 1)[-1])) or []
                i = same[0] if len(same) == 1 else None
            if i is not None and i not in out:
                out.append(i)
        return tuple(out)

    def training(self) -> list[tuple]:
        """The person's own requests count three times: they are few and the ones that matter."""
        return self.written + self.asked * 3 + self.alone + self.talk

    def text(self, row: tuple, rng: Optional[random.Random] = None) -> str:
        """The row as the model reads it; with ``rng``, sometimes typed in a hurry or from inside its app."""
        tools, said, context, style = row
        app = self.tools[tools[0]]["app"] if tools[0] >= 0 else ""
        if style == "sigue":
            return as_asked(said, before=context or "")
        if style == "delante":
            return as_asked(said, app=app, item=context or "")
        if rng is None:
            return as_asked(said)
        if rng.random() < 0.2:
            said = hurried(said, rng)
        return as_asked(said, app=app if app and rng.random() < 0.08 else "")


# ------------------------------------------------------------------------------------------------ the model
class Encoder:
    def __init__(self, args: dict[str, Any], device: str):
        import numpy as np
        import torch
        import transformers
        try:
            import onnx
        except ImportError as exc:
            raise C.WorkerError("router_no_onnx") from exc
        self.torch, self.device = torch, device
        if args.get("start"):
            folder = Path(args["start"])
            self.settings = json.loads((folder / "encoder.json").read_text(encoding="utf-8"))
            if not self.settings.get("arch"):
                raise C.WorkerError("router_other_shape", missing="arch")
            self.graph = onnx.load(str(folder / "model.onnx"))
            weights, shape = read_weights(self.graph), dict(self.settings["arch"])
        else:
            folder = Path(args["base"])
            self.graph = onnx.load(str(args["graph"]))
            whole = transformers.AutoModel.from_pretrained(str(folder), dtype=torch.float32)
            weights = {k: v.numpy() for k, v in whole.state_dict().items() if k.endswith(".weight")}
            shape = {k: v for k, v in whole.config.to_dict().items() if k not in ("_name_or_path", "transformers_version")}
            self.settings = {"pooling": "mean", "normalize": True, "dims": int(whole.config.hidden_size), "query_prefix": "", "doc_prefix": "", "max_tokens": 192,
                             "pad_id": int(whole.config.pad_token_id or 0), "arch": dict(shape)}
            write_weights(self.graph, weights)                  # says so now, and not after the training, when the layers are not the ones of the graph
        config = transformers.AutoConfig.for_model(shape.pop("model_type"), **shape)
        self.model = transformers.AutoModel.from_config(config, dtype=torch.float32, attn_implementation="sdpa")
        loaded = self.model.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()}, strict=False)
        lost = [k for k in loaded.missing_keys if k.endswith(".weight")] + list(loaded.unexpected_keys)
        if lost:
            raise C.WorkerError("router_other_shape", missing=", ".join(lost[:4]))
        self.model.to(device).train()
        from tokenizers import Tokenizer
        self.tokenizer_path = folder / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.no_padding()
        self.pad = int(self.settings.get("pad_id") or 0)

    def vectors(self, texts: list[str], limit: int) -> Any:
        torch = self.torch
        self.tokenizer.enable_truncation(limit)
        ids = [e.ids for e in self.tokenizer.encode_batch(texts)]
        width = max(2, max(map(len, ids)))
        tokens = torch.tensor([i + [self.pad] * (width - len(i)) for i in ids], device=self.device)
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids], device=self.device)
        with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
            hidden = self.model(input_ids=tokens, attention_mask=mask).last_hidden_state
        weight = mask.unsqueeze(-1).float()
        return torch.nn.functional.normalize((hidden.float() * weight).sum(1) / weight.sum(1).clamp(min=1.0), dim=-1)

    def all(self, texts: list[str], limit: int, batch: int = 256) -> Any:
        """Vectors of many texts, in their order."""
        torch = self.torch
        self.model.eval()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = torch.zeros(len(texts), int(self.settings["dims"]))
        with torch.no_grad():
            for start in range(0, len(order), batch):
                part = order[start:start + batch]
                out[part] = self.vectors([texts[i] for i in part], limit).cpu()
        self.model.train()
        return out

    def weights(self) -> dict[str, Any]:
        return {k: v.detach().float().cpu().numpy().copy() for k, v in self.model.state_dict().items() if k.endswith(".weight")}

    def load(self, weights: dict[str, Any]) -> None:
        self.model.load_state_dict({k: self.torch.from_numpy(v) for k, v in weights.items()}, strict=False)

    def save(self, out: Path, name: str) -> None:
        import onnx
        out.mkdir(parents=True, exist_ok=True)
        onnx.save(write_weights(self.graph, self.weights()), str(out / "model.onnx"))
        shutil.copyfile(self.tokenizer_path, out / "tokenizer.json")
        (out / "encoder.json").write_text(json.dumps({**self.settings, "id": name}), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ teaching it
Result = dict[str, dict[str, Any]]


def measure(encoder: Encoder, lessons: Lessons, tools: Any, groups: Any) -> Result:
    """How often a tool that solves the request is among the first one, five and ten, by meaning alone."""
    torch = encoder.torch
    out: Result = {}
    for part in ("asked", "written"):
        rows = lessons.kept[part]
        if not rows:
            continue
        near = encoder.all([lessons.text(r) for r in rows], QUERY_TOKENS) @ tools.T
        hits = dict.fromkeys(KS, 0)
        for i, row in enumerate(rows):
            good = torch.isin(groups, groups[list(row[0])])
            place = int((near[i][~good] > near[i][good].max()).sum())
            for k in KS:
                hits[k] += place < k
        out[part] = {"n": len(rows), **{f"at_{k}": round(hits[k] / len(rows), 4) for k in KS}}
    return out


def score(result: Result) -> float:
    """What decides: the mean of the three, the person's own requests above the written ones."""
    share = {k: (2.0 if k == "asked" else 1.0) * min(1.0, v["n"] / 50) for k, v in result.items()}
    return sum(share[k] * sum(v[f"at_{n}"] for n in KS) / len(KS) for k, v in result.items()) / (sum(share.values()) or 1.0)


def batches(rows: list[tuple], size: int, tools: list[dict[str, Any]], rng: random.Random) -> list[list[tuple]]:
    """Half of the batches mix everything; in the other half the rows of one app go together, which is where it is easy to mistake a tool."""
    rng.shuffle(rows)
    half = len(rows) // 2
    by_app: dict[str, list[tuple]] = collections.defaultdict(list)
    for r in rows[:half]:
        by_app[tools[r[0][0]]["app"] if r[0][0] >= 0 else "\0"].append(r)
    blocks = [v[i:i + 32] for v in by_app.values() for i in range(0, len(v), 32)]
    rng.shuffle(blocks)
    together = [r for b in blocks for r in b]
    out = [part[i:i + size] for part in (together, rows[half:]) for i in range(0, len(part), size)]
    out = [b for b in out if len(b) > 1]
    rng.shuffle(out)
    return out


def loss_of(encoder: Encoder, part: list[tuple], lessons: Lessons, texts: list[str], groups: Any, close: list[list[int]], rng: random.Random) -> Any:
    """Each request against the tools of the whole batch, its own among them and one it is easily mistaken for."""
    torch = encoder.torch
    nn = torch.nn.functional
    wanted = [rng.choice(r[0]) if r[0][0] >= 0 else len(lessons.tools) for r in part]
    shown = list(dict.fromkeys(wanted + [rng.choice(close[w][1:] or [w]) for w in wanted]))
    at = {t: i for i, t in enumerate(shown)}
    asked = encoder.vectors([lessons.text(r, rng) for r in part], QUERY_TOKENS)
    offered = encoder.vectors([texts[t] for t in shown], TOOL_TOKENS)
    here = torch.arange(len(part), device=encoder.device)
    label = torch.tensor([at[w] for w in wanted], device=encoder.device)
    own = groups[torch.tensor(wanted, device=encoder.device)]
    also = groups[torch.tensor(shown, device=encoder.device)][None, :] == own[:, None]       # the same tool under another name is not a mistake
    for i, r in enumerate(part):
        for t in r[0]:                                                                       # nor is another tool that the request also used
            if t in at:
                also[i, at[t]] = True
    also[here, label] = False
    loss = nn.cross_entropy((asked @ offered.T / SHARPNESS).masked_fill(also, -1e4), label)
    twins = own[None, :] == own[:, None]
    twins.fill_diagonal_(False)
    loss = loss + 0.3 * nn.cross_entropy((offered[label] @ asked.T / SHARPNESS).masked_fill(twins, -1e4), here)
    paired = twins.any(1)
    if int(paired.sum()) > 8:                                                                # requests of one tool stay close: the assistant remembers with that
        near = (asked @ asked.T / SHARPNESS).masked_fill(torch.eye(len(part), dtype=torch.bool, device=encoder.device), -1e4)
        loss = loss + 0.15 * (torch.logsumexp(near, 1) - torch.logsumexp(near.masked_fill(~twins, -1e4), 1))[paired].mean()
    return loss


def teach(encoder: Encoder, lessons: Lessons, args: dict[str, Any], talk_text: str) -> dict[str, Any]:
    torch = encoder.torch
    seed = int(args.get("seed") or 1)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tools = lessons.tools
    texts = [t["text"] for t in tools] + [talk_text]             # conversation is one more thing a request can need
    same: dict[tuple[str, str], int] = {}
    groups = torch.tensor([same.setdefault((t["id"].rsplit("__", 1)[-1], t["text"].split(" · ", 1)[-1][:180]), len(same)) for t in tools] + [len(tools) + 1])
    on_device = groups.to(encoder.device)
    rows = lessons.training()
    size, epochs = max(2, int(args.get("batch") or 256)), max(1, int(args.get("epochs") or 2))
    steps = epochs * max(1, math.ceil(len(rows) / size))
    parameters = [p for p in encoder.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": [p for p in parameters if p.ndim > 1], "weight_decay": 0.01}, {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0}],
                                  lr=float(args.get("lr") or 5e-5))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, 0.06 * steps)) * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    vectors = encoder.all(texts, TOOL_TOKENS)
    before = measure(encoder, lessons, vectors[:-1], groups[:-1])
    best, best_score, best_epoch, after = encoder.weights(), score(before), 0, before
    C.emit("eval", step=0, eval_loss=round(1 - best_score, 4))
    step, started, cooler = 0, time.time(), C.Cooler(int(args.get("max_temp") or 0))
    for epoch in range(1, epochs + 1):
        close = (vectors @ vectors.T).topk(min(16, len(texts)), dim=1).indices.tolist()          # the tools it still mistakes for each other
        for part in batches(rows, size, tools, rng):
            if C.STOP.is_set():
                if C.finish_requested():
                    break
                raise KeyboardInterrupt
            cooler.rest()
            loss = loss_of(encoder, part, lessons, texts, on_device, close, rng)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 5 == 0 or step >= steps:
                passed = time.time() - started
                C.emit("progress", step=min(step, steps), total=steps, loss=round(float(loss.detach()), 4), lr=schedule.get_last_lr()[0], epoch=round(step / steps * epochs, 2),
                       eta_s=max(0, round(passed / step * (steps - step))))
        vectors = encoder.all(texts, TOOL_TOKENS)
        now = measure(encoder, lessons, vectors[:-1], groups[:-1])
        C.emit("eval", step=step, eval_loss=round(1 - score(now), 4))
        C.log(f"epoch {epoch}: {json.dumps(now)}")
        if score(now) > best_score:
            best, best_score, best_epoch, after = encoder.weights(), score(now), epoch, now
        if C.STOP.is_set():
            break
    encoder.load(best)
    return {"before": before, "after": after, "epoch": best_epoch, "better": best_epoch > 0, "steps": step}


# ------------------------------------------------------------------------------------------------ only conversation
def read_talk(encoder: Encoder, lessons: Lessons, text: str) -> Optional[dict[str, Any]]:
    """The reading of "this only wants an answer": the vector of the request, how near the nearest tool is and how near conversation is.
    None without enough conversation to learn it from."""
    torch = encoder.torch
    if len(lessons.talk) < 100:
        return None
    rng = random.Random(8)
    tools, own = encoder.all([t["text"] for t in lessons.tools], TOOL_TOKENS), encoder.all([text], TOOL_TOKENS)[0]
    asking = rng.sample(lessons.written, min(len(lessons.written), 12000)) + lessons.asked
    texts = [lessons.text(r) for r in lessons.talk] + [hurried(r[1], rng) for r in lessons.talk[:1500]]
    talks = len(texts)
    vectors = encoder.all(texts + [lessons.text(r, rng) for r in asking], QUERY_TOKENS)
    table = torch.cat([vectors, (vectors @ tools.T).max(1, keepdim=True).values, (vectors @ own)[:, None]], 1)
    answer = torch.cat([torch.ones(talks), torch.zeros(len(vectors) - talks)])
    weights = torch.zeros(table.shape[1] + 1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=300, line_search_fn="strong_wolfe")

    def closure() -> Any:
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(table @ weights[:-1] + weights[-1], answer) + (weights[:-1] ** 2).sum() / (4 * len(table))
        loss.backward()
        return loss

    optimizer.step(closure)
    found = [round(float(x), 4) for x in weights.detach()]
    return {"vector": found[:-3], "near": found[-3], "text_near": found[-2], "text": text, "bias": found[-1]}


def talk_right(encoder: Encoder, lessons: Lessons, talk: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Share of the conversation kept apart that is read as such, and of the requests mistaken for it."""
    torch = encoder.torch
    if not talk or not lessons.kept["talk"]:
        return {}
    tools, own = encoder.all([t["text"] for t in lessons.tools], TOOL_TOKENS), encoder.all([talk["text"]], TOOL_TOKENS)[0]

    def share(rows: list[tuple]) -> Optional[float]:
        if not rows:
            return None
        v = encoder.all([lessons.text(r) for r in rows], QUERY_TOKENS)
        logits = v @ torch.tensor(talk["vector"]) + talk["near"] * (v @ tools.T).max(1).values + talk["text_near"] * (v @ own) + talk["bias"]
        return round(float((logits > 0).float().mean()), 4)

    return {"n": len(lessons.kept["talk"]), "read": share(lessons.kept["talk"]), "mistaken": share(lessons.kept["written"] + lessons.kept["asked"])}


# ------------------------------------------------------------------------------------------------ the run
def train(args: dict[str, Any]) -> None:
    if args.get("device") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""                        # before torch looks: it would take a share of a card it does not need
    import torch
    device = "cuda" if args.get("device") != "cpu" and torch.cuda.is_available() else "cpu"
    tools = json.loads(Path(args["tools"]).read_text(encoding="utf-8"))
    if len(tools) < 2:
        raise C.WorkerError("router_no_tools")
    lessons = Lessons(tools, rows_of(args.get("lessons") or ""), rows_of(args.get("asked") or ""), int(args.get("seed") or 1))
    C.log(f"{len(tools)} tools, {len(lessons.written)} written requests, {len(lessons.asked)} solved ones, {len(lessons.talk)} of conversation; "
          f"kept apart: {len(lessons.kept['asked'])} solved and {len(lessons.kept['written'])} written")
    encoder = Encoder(args, device)
    router = json.loads(Path(args["settings"]).read_text(encoding="utf-8"))
    talk_text = str((router.get("talk") or {}).get("text") or router.pop("talk_text", ""))
    result = teach(encoder, lessons, args, talk_text)
    if result["better"]:                                               # the reading of conversation looks at the vectors, so it changes with them
        router["talk"] = read_talk(encoder, lessons, talk_text) or router.get("talk")
    if not router.get("talk"):
        router.pop("talk", None)
    result["talk"] = talk_right(encoder, lessons, router.get("talk"))
    result["learned"] = {"tools": len(tools), "written": len(lessons.written), "asked": len(lessons.asked), "conversation": len(lessons.talk),
                         "tools_alone": len({r[0][0] for r in lessons.alone})}
    out = Path(args["out"])
    encoder.save(out, str(args["id"]))
    router["made"] = {"tools": len(tools), "requests": len(lessons.training()), "at": round(time.time())}
    router["measured"] = {"before": result["before"], "after": result["after"]}
    (out / "router.json").write_text(json.dumps(router, ensure_ascii=False), encoding="utf-8")
    C.emit("result", data=result)


if __name__ == "__main__":
    sys.exit(C.run_worker(train))
