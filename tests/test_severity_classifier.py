from __future__ import annotations

import pytest
from src.severity.severity_classifier import SeverityClassifier, LOW, MEDIUM, HIGH


def test_severity_classifier_thresholds():
    classifier = SeverityClassifier(low_threshold=0.01, medium_threshold=0.04)

    # Below low threshold -> LOW
    assert classifier.classify(0.005) == LOW
    assert classifier.classify(0.0) == LOW

    # Between low and medium -> MEDIUM
    assert classifier.classify(0.01) == MEDIUM
    assert classifier.classify(0.025) == MEDIUM

    # At or above medium threshold -> HIGH
    assert classifier.classify(0.04) == HIGH
    assert classifier.classify(0.10) == HIGH


def test_severity_classifier_negative_input():
    classifier = SeverityClassifier()
    assert classifier.classify(-0.1) == LOW
