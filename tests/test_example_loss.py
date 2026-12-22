"""The trainer's loss per example, its two-answer evaluation and the figures of a GPU that shares the computer's memory."""

from __future__ import annotations

import pytest

from pygmalion_hoard import gpus
from pygmalion_hoard.datasets import operations as ops
from pygmalion_hoard.datasets.formats import normalize_record, to_kind
from pygmalion_hoard.workers import train_lora as T


def test_a_letter_counts_as_much_as_a_paragraph():
    short, long = [T.IGNORE, T.IGNORE, 5], [T.IGNORE, 7, 8, 9, 10, 11]
    assert sum(T.example_weights(short)) == pytest.approx(1) and sum(T.example_weights(long, 0.3)) == pytest.approx(0.3)
    shared = T.example_weights(long, 1.0, 0.7)
    assert shared[1] == pytest.approx(0.7) and shared[2:] == pytest.approx([0.075] * 4)
    examples = [{"input_ids": short, "labels": short, "weights": T.example_weights(short)}, {"input_ids": long, "labels": long, "weights": T.example_weights(long, 0.3)}]
    assert T.scored_in_step(examples, [[0], [1]]) == pytest.approx(1.3)
    assert T.weight_rows(examples[:1], 5) == [[0.0, 0.0, 1.0, 0.0, 0.0]]
    assert T.scored_in_step([{"labels": long}], [[0]]) == 5, "without weights it is the number of labelled tokens, as always"


def test_rank_quality_is_the_area_under_the_curve():
    assert T.rank_quality([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == pytest.approx(0.75)
    assert T.rank_quality([1, 1], [True, False]) == pytest.approx(0.5)
    assert T.rank_quality([1, 2], [True, True]) is None


def test_a_hot_gpu_rests_until_it_cools():
    from pygmalion_hoard.workers._common import Cooler
    now, degrees = [0.0], [70, 86, 85, 82, 78, 60]
    cooler = Cooler(85, read=lambda: degrees.pop(0), clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert cooler.rest() == 0 and cooler.rest() == 0 and len(degrees) == 5, "it is not asked at every batch"
    now[0] = 10.0
    assert cooler.rest() == 6.0 and cooler.rested == 6.0 and degrees == [60]
    assert Cooler(0, read=lambda: 200).rest() == 0


def test_asking_many_questions_rests_too(monkeypatch):
    import contextlib

    from pygmalion_hoard.workers import logit_judge

    made = []

    class Rest:
        def __init__(self, limit):
            made.append([limit, 0])

        def rest(self):
            made[-1][1] += 1

    class Tokenizer:
        chat_template = None

        def encode(self, text, add_special_tokens=False):
            return [ord(text.strip()[0])]

    engine = type("Engine", (), {"tokenizer": Tokenizer(), "variant": lambda self, name: contextlib.nullcontext(),
                                 "last_logprobs": lambda self, texts, ids: [{i: -1.0 for i in ids} for _ in texts]})()
    monkeypatch.setattr(logit_judge.C, "Cooler", Rest)
    asked = [{"key": str(n), "messages": [{"role": "user", "content": "?"}], "labels": ["A", "B"]} for n in range(10)]
    out = logit_judge.run_requests(engine, {"requests": asked, "batch": 4, "max_temp": 80})
    assert made == [[80, 3]] and len(out["base"]) == 10


def test_a_cut_evaluation_still_covers_the_whole_period():
    assert T.spread(list(range(100)), 4) == [0, 25, 50, 75] and T.spread([1, 2], 5) == [1, 2]


def test_records_keep_their_weight_and_the_split_of_their_source():
    rec = normalize_record({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}], "weight": 0.3})
    assert rec["weight"] == 0.3 and to_kind(rec, "chat")["weight"] == 0.3
    assert "weight" not in normalize_record({"text": "x", "weight": 2})
    assert ops.split_of_source([0, 1, 2], {0: "train", 2: "eval"})["eval"] == [2]
    assert ops.split_of_source([0, 1], {0: "", 1: "train"}) is None


def test_a_gpu_without_memory_of_its_own_reports_the_computers(monkeypatch, tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       127533056 kB\nMemFree: 1 kB\nMemAvailable:   104857600 kB\n")
    monkeypatch.setattr(gpus, "shared_memory", lambda path=str(info), real=gpus.shared_memory: real(path))
    monkeypatch.setattr(gpus, "run_capture", lambda argv, timeout_s: (0, "0, NVIDIA GB10, [N/A], [N/A]\n1, NVIDIA RTX, 16311, 311\n", ""))
    one, two = gpus.query_gpus()
    assert one["unified"] and one["total_mb"] == 124544 and one["free_mb"] == 102400
    assert two["free_mb"] == 16000 and "unified" not in two


def test_a_computer_can_say_that_it_reserves_no_gpu(ctx):
    assert ctx.svc.settings.get("gpus.reserved") == "0,1"
    ctx.svc.settings.set({"gpus.reserved": "", "gpus.allowed": "0"})
    assert ctx.svc.settings.intlist("gpus.reserved") == [] and ctx.svc.settings.intlist("gpus.allowed") == [0]
