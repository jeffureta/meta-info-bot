"""metactl: Strictly $0 cost-free Meta Llama OpenRouter Info Bot CLI."""

__version__ = "0.1.0"


class MetaError(Exception):
    """Base error with structured code and CLI exit code."""

    code = "ERROR"
    exit_code = 1

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class CostPolicyBlockedError(MetaError):
    code = "COST_POLICY_BLOCKED"
    exit_code = 2


class AuthMissingError(MetaError):
    code = "AUTH_MISSING"
    exit_code = 3


class RateLimitedError(MetaError):
    code = "RATE_LIMITED"
    exit_code = 4


class ModelUnavailableError(MetaError):
    code = "MODEL_UNAVAILABLE"
    exit_code = 5


class NetworkError(MetaError):
    code = "NETWORK_ERROR"
    exit_code = 6
