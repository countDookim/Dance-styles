"""Majority-class baseline - always predicts the most frequent scene. The floor."""
from sklearn.dummy import DummyClassifier

def build():
    return DummyClassifier(strategy="most_frequent")
