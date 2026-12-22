"""Yes/no predictors measured on known answers: the figures, the intervals and the run history."""

from __future__ import annotations

import random

import pytest

from evaluation_tests.conftest import tool
from evaluation_tests.helpers import build_services
from galton_hoard.errors import GaltonError
from galton_hoard.verdicts import metrics as M


def _world(n: int = 400, seed: int = 3):
    rng = random.Random(seed)
    cases, good, noise = [], {}, {}
    for i in range(n):
        y = 1 if rng.random() < 0.3 else 0
        cid = f"c{i}"
        cases.append({"id": cid, "y": y, "group": f"t{i // 2}", "label": "one" if i % 3 else "two", "part": "valid" if i < n // 3 else "test"})
        good[cid] = min(0.99, max(0.01, rng.gauss(0.62 if y else 0.38, 0.15)))
        noise[cid] = rng.random()
    return cases, good, noise


def test_ranking_figures_match_hand_counts():
    y, p = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    assert M.auroc(y, p) == pytest.approx(0.75)                       # of the four pairs, one is the wrong way round
    assert M.average_precision(y, p) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert M.auroc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    c = M.confusion(y, p, 0.75)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)


def test_calibration_corrects_an_overconfident_score():
    rng = random.Random(1)
    truth = [1 if rng.random() < 0.2 else 0 for _ in range(600)]
    said = [0.9 if t and rng.random() < 0.6 else 0.7 for t in truth]
    how = M.fit_calibration(truth, said)
    assert M.brier(truth, M.calibrated(said, how)) < M.brier(truth, said) - 0.1


def test_calibration_of_a_score_that_is_always_low_does_not_run_away():
    """A model that says 2 to 20 % of everything while a third is true: the first full step lands so far that the fit used to explode."""
    rng = random.Random(4)
    y, p = [], []
    for _ in range(900):
        truth = rng.random() < 0.36
        y.append(int(truth))
        p.append(min(0.6, max(0.008, rng.lognormvariate(-2.6 if truth else -2.9, 0.75))))
    how = M.fit_calibration(y, p)
    fixed = M.calibrated(p, how)
    assert 0.05 <= how["slope"] < 3 and abs(float(fixed.mean()) - sum(y) / len(y)) < 0.02
    assert abs(M.auroc(y, fixed) - M.auroc(y, p)) < 1e-9


def test_calibration_never_turns_a_ranking_round():
    truth = [1 if i % 4 == 0 else 0 for i in range(200)]
    said = [0.2 if t else 0.6 + (i % 7) / 100 for i, t in enumerate(truth)]
    how = M.fit_calibration(truth, said)
    assert how["slope"] == pytest.approx(M.MIN_SLOPE)
    assert M.auroc(truth, M.calibrated(said, how)) == pytest.approx(M.auroc(truth, said))
    assert float(M.calibrated(said, how).mean()) == pytest.approx(0.25, abs=0.01)


def test_the_threshold_reaches_the_precision_asked_for_or_comes_closest():
    truth = [1 if i % 5 < i // 40 else 0 for i in range(200)]                  # the share grows from 0 to 80 % with the score
    said = [i / 200 for i in range(200)]
    at = M.pick_threshold(truth, said, 0.6)
    assert M.confusion(truth, said, at)["precision"] >= 0.6 and at < M.pick_threshold(truth, said, 0.75)
    closest = M.confusion(truth, said, M.pick_threshold(truth, said, 0.99))
    assert closest["tp"] + closest["fp"] >= 15 and closest["precision"] > 0.75


def test_a_better_predictor_is_clear_and_noise_is_not():
    cases, good, noise = _world()
    out = M.compare(cases, [{"name": "noise", "scores": noise}, {"name": "good", "scores": good}], rounds=400)
    by_name = {s["name"]: s for s in out["systems"]}
    assert by_name["good"]["values"]["auroc"]["value"] > 0.8 and by_name["good"]["against"]["auroc"]["clear"]
    low, high = by_name["noise"]["values"]["auroc"]["interval"]
    assert low < 0.55 and high > 0.45 and high - low < 0.3
    assert {g["label"] for g in by_name["good"]["groups"]} == {"one", "two"}
    back = M.compare(cases, [{"name": "good", "scores": good}, {"name": "noise", "scores": noise}], rounds=400)
    assert not next(s for s in back["systems"] if s["name"] == "noise")["against"]["auroc"]["clear"]


def test_doubtful_answers_get_a_second_figure_without_them():
    cases, good, _noise = _world()
    assert "firm" not in M.compare(cases, [{"name": "good", "scores": good}], rounds=60)["systems"][0]
    for c in cases[::4]:
        c["y"], c["doubt"] = 1 - c["y"], True
    row = M.compare(cases, [{"name": "good", "scores": good}], rounds=60)["systems"][0]
    assert row["firm"]["n"] < row["n"] and row["firm"]["auroc"]["value"] > row["values"]["auroc"]["value"] + 0.1
    assert M.brief({"systems": [row]})["systems"][0]["firm"] == row["firm"]


def test_a_case_missing_in_one_system_is_left_out_for_all():
    cases, good, noise = _world(120)
    noise.pop("c100")
    out = M.compare(cases, [{"name": "a", "scores": good}, {"name": "b", "scores": noise}], rounds=60)
    assert out["dropped"] == 1 and {s["n"] for s in out["systems"]} == {out["test"]}


def test_the_tools_store_list_show_and_delete(tmp_path):
    svc = build_services(tmp_path)
    try:
        cases, good, noise = _world(150)
        made = tool(svc, "verdict_compare", cases=cases, systems=[{"name": "noise", "scores": noise}, {"name": "good", "scores": good}], label="prueba")
        assert made["baseline"] == "noise"
        assert tool(svc, "verdict_list")["runs"][0]["id"] == made["run"]
        assert tool(svc, "verdict_result")["test"] == made["test"]
        with pytest.raises(GaltonError):
            tool(svc, "verdict_delete", run=made["run"])
        assert tool(svc, "verdict_delete", run=made["run"], confirm=True)["deleted"] == made["run"]
        with pytest.raises(GaltonError):
            tool(svc, "verdict_compare", cases=[{"id": "a", "y": 2}], systems=[{"name": "x", "scores": {}}])
    finally:
        svc.db.close()
