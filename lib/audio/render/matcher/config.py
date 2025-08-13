from dataclasses import dataclass

class MatcherDefaults:
    # Configurable padding for reverb tails
    DEFAULT_PADDING_MS = 500
    # Maximum recommended peak level
    MAX_PEAK_LEVEL = 0.95
    # Crossfade duration for overlapping segments
    CROSSFADE_MS = 20
    # Threshold for soft limiting
    SOFT_LIMIT_THRESHOLD = 0.9
    # Default bit depth for output
    DEFAULT_BIT_DEPTH = 24

@dataclass
class MatcherConfig:
    """ Configuration for acoustic matching """
    padding_ms: int = MatcherDefaults.DEFAULT_PADDING_MS
    target_bit_depth: int = MatcherDefaults.DEFAULT_BIT_DEPTH