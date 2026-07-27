class BasePredict:
    """
    Base class for application-specific resource predictors.
    Provides a standardized interface for initialization and shared utility methods.
    """

    def __init__(self, input="."):
        self.input = input

    def predict(self, args):
        """
        Predict resources based on the provided arguments and mode.
        Returns: (gpu_cards, cpu_nodes, cpu_cores)
        """
        raise NotImplementedError("Subclasses must implement predict()")

    def _normalize_numeric(self, value):
        return str(value).split()[0].rstrip(",").replace("D", "E").replace("d", "e")

    def _safe_int(self, value, default=0):
        """Safely converts a value to an integer, handling strings with split."""
        try:
            return int(value.split()[0]) if isinstance(value, str) else int(value)
        except (ValueError, IndexError, TypeError):
            return default

    def _safe_float(self, value, default=0.0):
        """Safely converts a value to a float, handling strings with split."""
        try:
            return float(self._normalize_numeric(value))
        except (ValueError, IndexError, TypeError):
            return default
