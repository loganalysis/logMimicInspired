import pytest
from arbitration.voting import WeightedVoting, MajorityVoting


def test_weighted_voting_all_normal():
    voting = WeightedVoting()
    results = [
        {"detector": "a", "label": 0, "confidence": 0.9, "weight": 1.0},
        {"detector": "b", "label": 0, "confidence": 0.8, "weight": 1.0},
        {"detector": "c", "label": 0, "confidence": 0.7, "weight": 1.0},
    ]
    label, conf = voting.vote(results)
    assert label == 0


def test_weighted_voting_all_anomaly():
    voting = WeightedVoting()
    results = [
        {"detector": "a", "label": 1, "confidence": 0.9, "weight": 1.0},
        {"detector": "b", "label": 1, "confidence": 0.8, "weight": 1.0},
    ]
    label, conf = voting.vote(results)
    assert label == 1


def test_weighted_voting_weighted_decision():
    voting = WeightedVoting()
    results = [
        {"detector": "a", "label": 1, "confidence": 0.9, "weight": 2.0},
        {"detector": "b", "label": 0, "confidence": 0.8, "weight": 1.0},
    ]
    label, conf = voting.vote(results)
    assert label == 1


def test_majority_voting():
    voting = MajorityVoting()
    results = [
        {"detector": "a", "label": 1, "confidence": 0.9, "weight": 1.0},
        {"detector": "b", "label": 1, "confidence": 0.8, "weight": 1.0},
        {"detector": "c", "label": 0, "confidence": 0.7, "weight": 1.0},
    ]
    label, conf = voting.vote(results)
    assert label == 1


def test_majority_voting_tie():
    voting = MajorityVoting()
    results = [
        {"detector": "a", "label": 1, "confidence": 0.9, "weight": 1.0},
        {"detector": "b", "label": 0, "confidence": 0.8, "weight": 1.0},
    ]
    label, conf = voting.vote(results)
    assert label == 0
