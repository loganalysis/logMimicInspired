import pytest
import torch
import numpy as np
from detectors.protonet import ProtoNetDetector


def test_protonet_init():
    detector = ProtoNetDetector(name="protonet", config={"embedding_dim": 64})
    assert detector.name == "protonet"
    assert detector.embedding_dim == 64


def test_protonet_fit():
    detector = ProtoNetDetector(name="protonet", config={"embedding_dim": 64})
    support_set = [
        (["log a", "log b"], 0),
        (["log c", "log d"], 1),
    ]
    detector.fit(support_set)
    assert detector._fitted == True


def test_protonet_predict_without_fit():
    detector = ProtoNetDetector(name="protonet", config={"embedding_dim": 64})
    label, conf = detector.predict(["test log"])
    assert label == 0
    assert conf == 0.5
