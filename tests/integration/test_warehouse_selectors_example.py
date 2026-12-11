"""Example 13: four M-CBE selectors, fixed experts and selector-concept interventions."""

from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import sympy
import torch


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/high_level"))
    return import_module("13_interpretable_expert_selectors")


@pytest.fixture
def small_run(example, monkeypatch, tmp_path):
    """Small warehouse data and a Trainer that only saves the initial weights."""
    base = example.WarehouseDataModule

    class SmallWarehouseDataModule(base):
        def __init__(self, **kwargs):
            super().__init__(d_range=(4, 6), h_range=(2, 5), repeats=1, cell_size=4, **kwargs)

    class Checkpoint:
        def __init__(self, dirpath, **kwargs):
            self.dirpath = Path(dirpath)
            self.dirpath.mkdir(parents=True, exist_ok=True)
            self.best_model_path = ""

    class Trainer:
        def __init__(self, callbacks, **kwargs):
            self.checkpoint = next(cb for cb in callbacks if isinstance(cb, Checkpoint))

        def fit(self, model, datamodule):
            path = self.checkpoint.dirpath / "best.ckpt"
            torch.save({"state_dict": model.state_dict()}, path)
            self.checkpoint.best_model_path = str(path)

    monkeypatch.setattr(example, "WarehouseDataModule", SmallWarehouseDataModule)
    monkeypatch.setattr(example, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(example, "ModelCheckpoint", Checkpoint)
    monkeypatch.setattr(example, "Trainer", Trainer)
    monkeypatch.setattr(example, "BATCH_SIZE", 8)
    return tmp_path / "results"


def concepts(door, box):
    return {"door_open": SimpleNamespace(tensor=torch.tensor(door, dtype=torch.float32)[:, None]),
            "box_present": SimpleNamespace(tensor=torch.tensor(box, dtype=torch.float32)[:, None])}


def test_only_the_four_requested_selectors_and_fixed_true_experts(example):
    assert list(example.VARIANTS) == ["Sym", "Sym-CBM", "Sym-CEM", "Sym-CBM-Logic"]
    assert example.EXPERT_CONCEPTS == ["d", "h"]
    assert example.SELECTOR_CONCEPTS == ["door_open", "box_present"]
    assert example.TRUE_FORMULAS == [sympy.sympify("d"), sympy.sympify("d + 2*h")]


def test_true_expert_is_direct_only_for_open_door_without_box(example):
    truth = concepts([0, 0, 1, 1], [0, 1, 0, 1])
    assert example.true_expert_index(truth).tolist() == [1, 1, 0, 1]


def test_noise_is_reproducible_clipped_and_optional(example):
    images = torch.rand(3, 3, 8, 8)
    noisy = example.add_noise(images, .2, 7)
    assert torch.equal(noisy, example.add_noise(images, .2, 7))
    assert not torch.equal(noisy, example.add_noise(images, .2, 8))
    assert 0 <= noisy.min() and noisy.max() <= 1
    assert torch.equal(example.add_noise(images, 0., 7), images)


def test_example_choice_prefers_the_reference_narrative(example):
    def candidate(seed, original_changes, same, changed):
        state = lambda expert: dict(expert=expert)
        return dict(seed=seed, position=0, same_concept_predictions=same,
                    changed_concepts=changed, true_route="direct",
                    original=dict(before=state(1), after=state(0 if original_changes else 1)),
                    logic=dict(before=state(1), after=state(0)))

    best = candidate(3, False, True, ["door_open"])
    others = [candidate(0, True, True, ["door_open"]),
              candidate(1, False, False, ["door_open"]),
              candidate(2, False, True, ["door_open", "box_present"]),
              candidate(0, False, True, [])]
    assert example.find_example(others + [best]) is best
    # Remaining ties go to the first candidate (seed, then test position).
    assert example.find_example([best, dict(best, seed=4)]) is best
    assert example.find_example([]) is None


def test_only_samples_whose_correct_route_is_direct_qualify(example):
    """Both models wrong before and Logic right after is not enough: the
    figure needs the direct path as the correct route."""
    door, box = [1, 1, 0, 0], [0, 0, 1, 1]          # direct, direct, detour, detour
    truth = concepts(door, box)
    truth["steps"] = SimpleNamespace(tensor=torch.tensor([[4.], [6.], [8.], [10.]]))
    true_expert = example.true_expert_index(truth)    # [0, 0, 1, 1]

    def output(experts, concepts_=None):
        experts = torch.tensor(experts)
        logits = torch.nn.functional.one_hot(experts, 2).float()
        samples = {n: SimpleNamespace(tensor=torch.tensor(v, dtype=torch.float32)[:, None])
                   for n, v in (concepts_ or {}).items()}
        return SimpleNamespace(logits={"selector": SimpleNamespace(tensor=logits)},
                               value={"steps": SimpleNamespace(tensor=torch.zeros(4, 1))},
                               samples=samples)

    # Every sample: both models pick the wrong expert, Logic picks the right one after.
    wrong = (1 - true_expert).tolist()
    predicted = {"door_open": [0, 0, 0, 0], "box_present": [0, 0, 1, 1]}
    outputs = {name: {"before": output(wrong, predicted), "after": output(after)}
               for name, after in (("Sym", wrong), ("Sym-CBM-Logic", true_expert.tolist()))}
    candidates = example.example_candidates(0, torch.arange(4), truth, true_expert, outputs)

    assert [c["position"] for c in candidates] == [0, 1]
    assert all(c["true_route"] == "direct" for c in candidates)
    assert all(c["logic"]["before"]["route"] == "detour" for c in candidates)
    assert all(c["logic"]["after"]["route"] == "direct" for c in candidates)
    assert candidates[0]["changed_concepts"] == ["door_open"]


def test_main_trains_intervenes_and_reloads(example, small_run, capsys):
    argv = ["--output-dir", str(small_run), "--seeds", "0", "1", "--steps", "10"]
    example.main(argv)

    frame = pd.read_csv(small_run / "interventions_per_seed.csv")
    probabilities = sorted(set(example.INTERVENTION_PROBABILITIES))
    assert set(frame["model_id"]) == set(example.VARIANTS)
    assert len(frame) == 2 * len(example.VARIANTS) * len(probabilities)
    # Nested masks: every sample is intervened at p = 1 and none at p = 0.
    full = frame[frame["p_int"] == 1]
    assert (full["n_intervened"] == full["n_intervened"].max()).all()
    assert (frame[frame["p_int"] == 0]["n_intervened"] == 0).all()
    for _, group in frame.groupby(["seed", "model_id"]):
        assert group.sort_values("p_int")["n_intervened"].is_monotonic_increasing
    # The original latent gate never reads the selector concepts.
    original = frame[frame["model_id"] == "Sym"]
    assert original.groupby("seed")["expert_accuracy"].nunique().eq(1).all()

    evaluation = json.loads((small_run / "example.json").read_text())
    assert evaluation["intervention_concepts"] == ["door_open", "box_present"]
    assert set(evaluation["logic_rules"]) == {"0", "1"}
    if evaluation["example"] is not None:
        chosen = evaluation["example"]
        assert chosen["true_route"] == "direct"
        assert chosen["original"]["before"]["expert"] != chosen["true_expert"]
        assert chosen["logic"]["before"]["expert"] != chosen["true_expert"]
        assert chosen["logic"]["after"]["expert"] == chosen["true_expert"]
    assert (small_run / example.FIGURE_FILE).stat().st_size > 0
    protocol = json.loads((small_run / "protocol.json").read_text())
    assert protocol["models"] == list(example.VARIANTS)

    # Reloading the saved weights reproduces the same evaluation exactly.
    example.main(argv + ["--evaluate-only"])
    pd.testing.assert_frame_equal(frame, pd.read_csv(small_run / "interventions_per_seed.csv"))
    capsys.readouterr()

    with pytest.raises(SystemExit):
        example.main(["--output-dir", str(small_run), "--seeds", "0", "--steps", "20"])
    assert "Different configuration" in capsys.readouterr().err


def test_evaluate_only_requires_saved_weights(example, small_run, capsys):
    with pytest.raises(SystemExit):
        example.main(["--output-dir", str(small_run), "--evaluate-only"])
    assert "Cannot evaluate without an existing protocol" in capsys.readouterr().err
