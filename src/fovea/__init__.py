"""Fovea: adaptive-depth looped typed-decision engine."""
from .engine import MODEL_PROFILES, Fovea, FoveaConfig
from .types import DecisionOutput

__all__ = ["Fovea", "FoveaConfig", "DecisionOutput", "MODEL_PROFILES"]
