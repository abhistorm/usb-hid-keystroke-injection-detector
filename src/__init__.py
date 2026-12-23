"""USB HID keystroke injection detector (synthetic, defensive research)."""
from .generator import Session, generate_dataset, HUMAN_FAMILIES, HARD_NEGATIVE_FAMILIES, ATTACK_FAMILIES
from .features import extract_features, FEATURE_NAMES
from .model import MLPClassifier
from .streaming import StreamingDetector
__all__ = ["Session", "generate_dataset", "extract_features", "FEATURE_NAMES",
           "MLPClassifier", "StreamingDetector", "HUMAN_FAMILIES",
           "HARD_NEGATIVE_FAMILIES", "ATTACK_FAMILIES"]
__version__ = "1.0.0"
