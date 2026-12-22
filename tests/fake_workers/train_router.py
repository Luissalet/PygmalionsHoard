"""Stand-in for workers/train_router.py: the same arguments, files and events, without teaching anything."""

import argparse
import json
from pathlib import Path


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


parser = argparse.ArgumentParser()
parser.add_argument("--args", required=True)
args = json.loads(Path(parser.parse_args().args).read_text(encoding="utf-8"))
rows = [line for line in Path(args["asked"]).read_text(encoding="utf-8").splitlines() if line]
written = [line for line in Path(args["lessons"]).read_text(encoding="utf-8").splitlines() if line]
emit("progress", step=1, total=2, loss=1.0)
out = Path(args["out"])
out.mkdir(parents=True)
for name in ("model.onnx", "tokenizer.json", "router.json"):
    (out / name).write_text("{}", encoding="utf-8")
(out / "encoder.json").write_text(json.dumps({"id": args["id"]}), encoding="utf-8")
part = {"n": 6, "at_1": 0.5, "at_5": 0.6, "at_10": 0.7}
emit("result", data={"before": {"asked": part}, "after": {"asked": {**part, "at_5": 0.8}}, "epoch": 1, "better": True, "steps": 2, "talk": {},
                     "learned": {"tools": 6, "written": len(written), "asked": len(rows), "conversation": 0, "tools_alone": 0}})
emit("done")
