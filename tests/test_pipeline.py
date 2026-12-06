"""CPU tests of the data and metric utilities (synthetic inputs only)."""
import numpy as np
import pytest

from lumen.data.audio import N_SAMPLES, repeat_pad, rms_normalize
from lumen.data.noise_extraction import background_intervals
from lumen.data.snuch import EXCLUDED, parse_label
from lumen.data.splits import balanced_validation_split
from lumen.metrics import classification_metrics
from lumen.operating_point import biased_predictions, search_class_bias


def test_repeat_pad_and_rms():
    cycle = np.arange(1, 5, dtype=np.float32)
    padded = repeat_pad(cycle, 10)
    assert padded.tolist() == [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    assert len(repeat_pad(np.ones(3 * N_SAMPLES, dtype=np.float32))) \
        == N_SAMPLES
    normalized = rms_normalize(np.random.randn(16000).astype(np.float32))
    assert np.sqrt((normalized ** 2).mean()) == pytest.approx(0.05, rel=1e-4)


def test_parse_label():
    assert parse_label("Wheezing") == 3
    assert parse_label(" crackle ") == 4
    for unusable in (None, float("nan"), "", "None", "Unknown",
                     "Wheezing, Crackle", "Rhonchi/Stridor", "Cough"):
        assert parse_label(unusable) == EXCLUDED


def test_background_intervals():
    gaps = background_intervals([(1.0, 2.0), (1.5, 3.0), (6.0, 7.0)],
                                total_sec=10.0, edge_margin_sec=0.1,
                                min_gap_sec=0.5)
    assert gaps == pytest.approx([(0.1, 0.9), (3.1, 5.9), (7.1, 9.9)])


def test_balanced_validation_split_is_deterministic_and_disjoint():
    rng = np.random.default_rng(0)
    recordings = [f"rec{i:02d}" for i in range(30)]
    segment_recordings = [r for r in recordings for _ in range(8)]
    labels = rng.integers(0, 3, len(segment_recordings))
    first = balanced_validation_split(
        recordings, segment_recordings, labels, 3, fold=1, trials=200,
        balance_tolerance=0.5)
    second = balanced_validation_split(
        recordings, segment_recordings, labels, 3, fold=1, trials=200,
        balance_tolerance=0.5)
    assert first == second
    train_ids, validation_ids, _ = first
    assert len(validation_ids) == 5
    assert not set(train_ids) & set(validation_ids)
    assert sorted(train_ids + validation_ids) == recordings


def test_classification_metrics_icbhi_score():
    #            predicted: N  A  B
    confusion = np.array([[8, 1, 1],    # Normal
                          [2, 3, 0],    # abnormal A
                          [1, 2, 2]])   # abnormal B
    targets = np.repeat(np.arange(3), confusion.sum(axis=1))
    preds = np.concatenate([np.repeat(np.arange(3), row)
                            for row in confusion])
    result = classification_metrics(preds, targets, num_classes=3)
    assert result["confusion_matrix"] == confusion.tolist()
    assert result["sp_icbhi"] == pytest.approx(8 / 10, abs=1e-5)
    assert result["se_icbhi"] == pytest.approx(5 / 10, abs=1e-5)
    assert result["score_icbhi"] == pytest.approx(0.65, abs=1e-5)


def test_bias_search_never_lowers_the_objective():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, 300)
    logits = rng.standard_normal((300, 4)) + np.eye(4)[labels]
    logits[:, 0] += 1.0  # a model biased towards Normal
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    bias, info = search_class_bias(probs, labels, classes=[1, 2, 3])
    assert bias[0] == 0.0
    objective = info["objective"]
    assert info["final"][objective] >= info["base"][objective]
    assert biased_predictions(probs, np.zeros(4)).tolist() \
        == probs.argmax(1).tolist()
