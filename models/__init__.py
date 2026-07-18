"""Model registry. Each name maps to a module exposing build() -> estimator.
Imports are lazy so a missing optional dep (e.g. catboost) only errors if asked."""
from importlib import import_module

REGISTRY = {
    "majority": "baseline",       # Phase 3 step 5 - floor
    "rf": "random_forest",        # Phase 3 step 6 - reference
    "catboost": "catboost_model",
    "svm": "svm",
    "logreg": "logreg",
    "mlp": "mlp",
}


def names():
    return list(REGISTRY)


def build(name):
    return import_module(f"{__name__}.{REGISTRY[name]}").build()
