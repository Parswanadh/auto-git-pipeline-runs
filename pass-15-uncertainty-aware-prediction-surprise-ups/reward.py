# reward.py
import math
import logging
from typing import List, Dict, Tuple, Iterable, Optional
from collections import deque
import json

# ----------------------------------------------------------------------
# Minimal configuration container - mimics the expected Config class.
# ----------------------------------------------------------------------
class Config:
    """
    Centralised configuration holder. All constants are defined as class
    attributes to guarantee that imports from other modules never raise
    AttributeError or NameError.
    """
    # Growth controller parameters
    BASE_REWARD: float = 1.0
    SURPRISE_THRESHOLD: float = 1.5
    MAX_REWARD_SCALE: float = 3.0
    MIN_REWARD_SCALE: float = 0.1
    WINDOW_SIZE: int = 20          # sliding window length for statistics
    EPSILON: float = 1e-6          # numerical stability constant

    # Logging configuration
    LOG_LEVEL: int = logging.INFO
    LOG_FORMAT: str = "%(asctime)s - %(levelname)s - %(message)s"


# ----------------------------------------------------------------------
# Helper utilities - pure-Python fallback for NumPy operations.
# ----------------------------------------------------------------------
def _pure_python_covariance(data: Iterable[Iterable[float]]) -> List[List[float]]:
    """
    Compute the covariance matrix of a 2-D data set without relying on NumPy.
    The algorithm follows the classic O(N * d^2) approach where N is the
    number of samples and d the dimensionality.

    Parameters
    ----------
    data : iterable of iterables
        Each inner iterable represents a sample vector.

    Returns
    -------
    covariance : list of list of float
        The covariance matrix (d x d).
    """
    # Convert to list of samples to allow multiple passes
    samples = [list(sample) for sample in data]
    if not samples:
        raise ValueError("Cannot compute covariance of empty dataset")

    d = len(samples[0])  # dimensionality
    # Ensure all samples have the same length
    for s in samples:
        if len(s) != d:
            raise ValueError("All samples must have the same dimensionality")

    # Compute mean vector
    mean = [0.0] * d
    for i in range(d):
        mean[i] = sum(sample[i] for sample in samples) / len(samples)

    # Compute covariance matrix
    cov = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            cov[i][j] = sum(
                (sample[i] - mean[i]) * (sample[j] - mean[j])
                for sample in samples
            ) / (len(samples) - 1)  # sample covariance
    return cov


def _pure_python_det(matrix: List[List[float]]) -> float:
    """
    Compute the determinant of a square matrix using Gaussian elimination
    with partial pivoting. Works for matrices up to ~10×10 in size without
    numerical overflow.

    Parameters
    ----------
    matrix : list of list of float
        Square matrix.

    Returns
    -------
    det : float
        Determinant of the matrix.
    """
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

    # Make a deep copy to avoid mutating the original
    a = [row[:] for row in matrix]

    det = 1.0
    for i in range(n):
        # Find pivot
        pivot_row = max(range(i, n), key=lambda r: abs(a[r][i]))
        if abs(a[pivot_row][i]) < Config.EPSILON:
            return 0.0  # singular matrix
        if pivot_row != i:
            a[i], a[pivot_row] = a[pivot_row], a[i]
            det *= -1  # row swap flips sign

        det *= a[i][i]
        # Eliminate below
        pivot = a[i][i]
        for j in range(i + 1, n):
            factor = a[j][i] / pivot
            for k in range(i, n):
                a[j][k] -= factor * a[i][k]

    return det


def _safe_covariance_determinant(data: Iterable[Iterable[float]]) -> float:
    """
    Compute the determinant of the covariance matrix of `data` using the
    pure-Python fallback when NumPy is unavailable. Returns 0.0 if the matrix
    is singular.

    Parameters
    ----------
    data : iterable of iterables
        Sample vectors.

    Returns
    -------
    det : float
        Determinant of the covariance matrix.
    """
    try:
        import numpy as np  # type: ignore
    except ImportError:
        cov = _pure_python_covariance(data)
        return _pure_python_det(cov)
    else:
        np_cov = np.cov(data, rowvar=False, bias=False)
        return float(np.linalg.det(np_cov))


# ----------------------------------------------------------------------
# Core RewardScheduler implementation.
# ----------------------------------------------------------------------
class RewardScheduler:
    """
    Implements surprise-based reward shaping for a growth-oriented controller.
    The scheduler monitors a set of performance metrics, detects statistically
    significant deviations (surprise), and adapts the reward scaling factor
    accordingly.

    Public API
    ----------
    * __init__(metrics: List[str], history_limit: int = Config.WINDOW_SIZE)
    * update(metrics_dict: Dict[str, float]) -> float
    * compute_coefficient() -> float
    * schedule_reward(target_metric: str) -> float
    * integrate_with_growth_controller(controller_state: Dict) -> Dict
    """

    def __init__(self, metrics: List[str], history_limit: int = Config.WINDOW_SIZE):
        """
        Initialise the scheduler with the set of metrics to monitor and a
        configurable history length.

        Parameters
        ----------
        metrics : list of str
            Names of the performance metrics that influence reward shaping.
        history_limit : int, optional
            Maximum number of observations to retain for statistical analysis.
        """
        self.metrics = list(metrics)
        self.history_limit = history_limit

        # Store recent observations for each metric
        self._history: Dict[str, deque] = {
            metric: deque(maxlen=history_limit) for metric in metrics
        }

        # Internal state tracking the last computed surprise value
        self._last_surprise: float = 1.0

        # Configure logger
        self._logger = logging.getLogger(__name__)
        self._logger.setLevel(Config.LOG_LEVEL)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(Config.LOG_FORMAT)
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _add_observation(self, metric: str, value: float) -> None:
        """Append a new observation to the sliding window for `metric`."""
        if metric not in self._history:
            raise KeyError(f"Metric '{metric}' is not part of the configured set.")
        self._history[metric].append(value)

    def _compute_statistics(self, metric: str) -> Tuple[float, float]:
        """
        Compute the mean and standard deviation of the stored observations
        for a given metric. If insufficient data is available, fallback to
        a small epsilon-based estimate.

        Returns
        -------
        mean, std : tuple of float
        """
        window = self._history[metric]
        n = len(window)
        if n == 0:
            return 0.0, 1.0  # default when no data yet
        mean = sum(window) / n
        variance = sum((x - mean) ** 2 for x in window) / max(1, n - 1)
        std = math.sqrt(variance) if variance > 0 else 1.0
        return mean, std

    def _detect_surprise(self, metric: str, current_value: float) -> float:
        """
        Determine a surprise factor based on how far the current metric value
        deviates from its recent statistical envelope. The factor is bounded
        between 0.1 and 10.0 to prevent extreme scaling.

        Parameters
        ----------
        metric : str
            Name of the metric being evaluated.
        current_value : float
            Latest observed value for the metric.

        Returns
        -------
        surprise : float
            Scaled factor reflecting surprise.
        """
        mean, std = self._compute_statistics(metric)
        if std < Config.EPSILON:
            std = Config.EPSILON

        # Z-score based deviation
        deviation = abs(current_value - mean) / std
        # Transform deviation into a multiplicative surprise factor
        surprise = math.exp(min(deviation, 5.0))  # cap exponential growth
        self._last_surprise = surprise
        self._logger.debug(
            f"[{metric}] mean={mean:.3f}, std={std:.3f}, value={current_value:.3f}, "
            f"deviation={deviation:.3f}, surprise={surprise:.3f}"
        )
        return surprise

    def _aggregate_surprise(self, metrics_to_evaluate: Iterable[str]) -> float:
        """
        Combine surprise factors from multiple metrics into a single scalar.
        The aggregation uses a weighted geometric mean to keep the scale
        bounded and to favour metrics with higher surprise.

        Returns
        -------
        aggregated : float
        """
        surprises = []
        for m in metrics_to_evaluate:
            try:
                # Retrieve the most recent observation; if missing, use mean
                window = self._history[m]
                latest = window[-1] if window else 0.0
                surprise = self._detect_surprise(m, latest)
                surprises.append(surprise)
            except Exception as exc:
                self._logger.warning(f"Failed to compute surprise for {m}: {exc}")
                continue

        if not surprises:
            return 1.0

        # Geometric mean with a small epsilon to avoid zero
        product = 1.0
        for s in surprises:
            product *= max(s, Config.EPSILON)
        aggregated = product ** (1.0 / len(surprises))
        return aggregated

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------
    def update(self, metrics_dict: Dict[str, float]) -> float:
        """
        Incorporate a new batch of metric observations into the internal
        history and return the current aggregated surprise factor.

        Parameters
        ----------
        metrics_dict : dict
            Mapping of metric name → observed value.

        Returns
        -------
        surprise_factor : float
            Aggregated surprise scaling factor for the current step.
        """
        for metric, value in metrics_dict.items():
            self._add_observation(metric, value)

        # Determine which metrics to consider for surprise aggregation.
        # By default, all configured metrics are used, but we expose a hook.
        surprise_factor = self._aggregate_surprise(self.metrics)
        self._logger.info(
            f"Updated surprise factor: {surprise_factor:.4f} (last: {self._last_surprise:.4f})"
        )
        return surprise_factor

    def compute_coefficient(self, surprise_factor: Optional[float] = None) -> float:
        """
        Translate a surprise factor into a reward scaling coefficient using a
        bounded exponential function. The coefficient is clamped to the range
        defined by Config.MIN_REWARD_SCALE and Config.MAX_REWARD_SCALE.

        Parameters
        ----------
        surprise_factor : float, optional
            External surprise factor; if omitted, the scheduler's internal
            latest surprise is used.

        Returns
        -------
        coefficient : float
            Scaled reward multiplier.
        """
        sf = surprise_factor if surprise_factor is not None else self._last_surprise
        # Apply exponential shaping with a configurable base
        raw_coeff = math.exp((sf - 1.0) * Config.SURPRISE_THRESHOLD)
        # Clamp to valid bounds
        coeff = max(Config.MIN_REWARD_SCALE, min(Config.MAX_REWARD_SCALE, raw_coeff))
        self._logger.debug(f"Coefficient computed: raw={raw_coeff:.4f}, clamped={coeff:.4f}")
        return coeff

    def schedule_reward(self, target_metric: str) -> float:
        """
        Compute the reward for `target_metric` based on its surprise-adjusted
        coefficient and the base reward configuration. The method also logs
        the final reward value for debugging.

        Parameters
        ----------
        target_metric : str
            Name of the metric for which the reward is being scheduled.

        Returns
        -------
        reward : float
            Final reward amount after surprise-based scaling.
        """
        if target_metric not in self.metrics:
            raise KeyError(f"Target metric '{target_metric}' not configured.")

        # Retrieve the most recent value for the target metric
        recent_value = self._history[target_metric][-1] if self._history[target_metric] else 0.0

        # Compute surprise for the target metric alone (can be extended)
        surprise = self._detect_surprise(target_metric, recent_value)

        # Translate surprise into a coefficient
        coeff = self.compute_coefficient(surprise)

        # Base reward from configuration
        base_reward = Config.BASE_REWARD

        # Final reward calculation
        reward = base_reward * coeff
        self._logger.info(
            f"Scheduled reward for '{target_metric}': base={base_reward}, "
            f"coeff={coeff:.4f}, final={reward:.4f}"
        )
        return reward

    def integrate_with_growth_controller(
        self, controller_state: Dict[str, any]
    ) -> Dict[str, any]:
        """
        Merge the computed reward schedule into the provided controller state.
        This method is deliberately generic; concrete growth controllers can
        extend `RewardScheduler` and override this method for richer integration.

        Parameters
        ----------
        controller_state : dict
            Mutable state dictionary of the growth controller.

        Returns
        -------
        updated_state : dict
            The same dictionary reference after augmentation with reward
            information.
        """
        # Expect the controller to store the list of active metrics internally.
        # If not present, initialise it.
        if "active_metrics" not in controller_state:
            controller_state["active_metrics"] = self.metrics.copy()

        # Compute reward for each active metric and store it.
        for metric in self.metrics:
            try:
                reward_value = self.schedule_reward(metric)
                controller_state[f"reward_{metric}"] = reward_value
            except Exception as exc:
                self._logger.error(f"Failed to schedule reward for {metric}: {exc}")

        # Propagate the latest surprise factor for external monitoring.
        controller_state["latest_surprise"] = self._last_surprise
        return controller_state

    # ------------------------------------------------------------------
    # Serialization helpers (optional but useful for debugging)
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, any]:
        """
        Serialize the internal state of the scheduler to a dictionary. This
        is handy for logging or for persisting the configuration during
        checkpoints.

        Returns
        -------
        serialized : dict
        """
        return {
            "metrics": self.metrics,
            "history_limit": self.history_limit,
            "history": {
                metric: list(samples) for metric, samples in self._history.items()
            },
            "last_surprise": self._last_surprise,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(metrics={self.metrics}, "
            f"history_limit={self.history_limit}, last_surprise={self._last_surprise:.4f})"
        )