# The model that chooses the tools

The assistant can have thousands of tools connected and gives a language model a handful per turn. A small text encoder chooses them: it turns a request and every tool into vectors and keeps the nearest ones, with a few other signals beside it. This page is about teaching that encoder again. It answers in milliseconds on a CPU, so it can be taught on one GPU in minutes.

## What it reads and where

Everything is in the assistant's `tool_router` folder (setting `router.folder`; empty: the assistant installed beside this app). Nothing is asked over the network and no key is needed.

| File | Written by | What it is |
|---|---|---|
| `model.onnx`, `tokenizer.json`, `encoder.json`, `router.json` | Pygmalion | The model in use; `router.json` holds the weight of each signal, the reading of conversation and what was measured |
| `tools.json` | the assistant | Every tool as the model reads it |
| `asked.sqlite3` | the assistant | Which tools solved each request, without its text; the text is read from the chats (`app.db`, read-only) while they exist |
| `lessons.jsonl.gz` | Pygmalion | The written requests the model learned from |

## A training

The button on the Tools page, or `router_train`:

1. Reads the tools and the person's solved requests, and the written ones of the model in use.
2. Asks the teacher model to write ten requests for each tool that has none (`write`: at most how many tools; skipped without a teacher). A tool still without requests teaches with its own name and description.
3. Keeps apart the newest fifth of the person's requests and a slice of the written ones, and measures the model in use with them.
4. Teaches it (`workers/train_router.py`): each request against the tools of the whole batch, half of the batches made of one app at a time, plus one tool it still mistakes for the right one. The person's requests count three times.
5. Measures again after each pass and keeps the best one (how often the right tool is the first, among the first five and among the first ten, the person's requests counting double). If none is better than the model in use, it says so and the model stays.
6. Writes the layers back into the same graph as eight-bit integers and, with `use`, puts it in the assistant's folder. The assistant notices within a minute and reads its tools again meanwhile.

`router_use` puts any training in place; `before` is the model that was there before the first change. The five newest trainings are kept, and the one in use.

## The first time

Without a model in place the run starts from a public base, `hotchpotch/bekko-embedding-v1-a8m` (MIT; download it on the Base models page). `router/graph.onnx` is its calculation without any weight and `router/start.json` the signal weights to begin with.

The trainer environment needs `onnx` besides torch and transformers.

## Privacy

The weights learn from one person's requests: they stay in the data folder and in the assistant's, and are never published. The copy of the requests that a job makes is deleted when it ends.
