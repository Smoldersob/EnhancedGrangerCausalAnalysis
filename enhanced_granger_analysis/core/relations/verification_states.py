from enum import Enum


class VerificationState(str, Enum):
    UNVERIFIED = "unverified"
    TRUE = "true"
    FALSE = "false"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"