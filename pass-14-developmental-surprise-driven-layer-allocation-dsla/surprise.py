from typing import Any, List, Sequence, Mapping, Dict
import math

EPS = 1e-8
DEFAULT_BASE_ENTROPY = 0.0
HIDDEN_DIM_DEFAULT = 128
MAX_LAYERS = 10

class Array:
    __slots__ = ("_data",)
    def __init__(self, data: Sequence[float]) -> None:
        self._data: List[float] = [float(x) for x in data]
    def __len__(self) -> int: return len(self._data)
    def __getitem__(self, idx: int) -> float: return self._data[idx]
    def __iter__(self): return iter(self._data)
    def __repr__(self) -> str: return f"Array({self._data})"
    def sum(self) -> float: return sum(self._data)
    def mean(self) -> float: return self.sum() / len(self._data) if self._data else 0.0
    def normalize(self) -> "Array":
        total = self.sum()
        if total == 0.0: uniform_val = 1.0 / len(self._data)
        else: uniform_val = 1.0 / total
        return Array([uniform_val] * len(self._data))
    def __eq__(self, other: Any) -> bool: return isinstance(other, Array) and self._data == other._data
    def __lt__(self, other: "Array") -> bool: return self.sum() < other.sum()

class SurpriseMetric:
    def __init__(self, base_entropy: float = DEFAULT_BASE_ENTROPY) -> None:
        self.base_entropy: float = base_entropy
    @staticmethod
    def _safe_log(x: float) -> float:
        safe_x = x if x > EPS else EPS
        return math.log(safe_x)
    @staticmethod
    def _to_array(v: Sequence[float]) -> "Array": return Array(v)
    def entropy(self, probs: Sequence[float]) -> float:
        if not probs: return 0.0
        arr = self._to_array(probs)
        total = arr.sum()
        if total == 0.0: uniform_val = 1.0 / len(arr._data)
        else: uniform_val = 1.0 / total
        return -sum(p * self._safe_log(p) for p in arr._data)
    def _kl_divergence(self, prev: Sequence[float], curr: Sequence[float]) -> float:
        max_len = max(len(prev), len(curr))
        prev_padded = list(prev) + [0.0] * (max_len - len(prev))
        curr_padded = list(curr) + [0.0] * (max_len - len(curr))
        sum_prev = sum(prev_padded)
        sum_curr = sum(curr_padded)
        if sum_prev == 0.0 or sum_curr == 0.0:
            prev_norm = Array([1.0 / max_len] * max_len)
            curr_norm = Array([1.0 / max_len] * max_len)
        else:
            prev_norm = Array(prev_padded).normalize()
            curr_norm = Array(curr_padded).normalize()
        kl_sum = 0.0
        for p, c in zip(prev_norm, curr_norm):
            p_val = p._data[0]
            c_val = c._data[0]
            kl_sum += p_val * (self._safe_log(p_val) - self._safe_log(c_val))
        return kl_sum
    def compute(self, prev: Sequence[float], curr: Sequence[float]) -> float:
        ent_prev = self.entropy(prev)
        ent_curr = self.entropy(curr)
        entropy_gain = ent_prev - ent_curr
        kl = self._kl_divergence(prev, curr)
        surprise_value = entropy_gain + kl + self.base_entropy
        return max(surprise_value, EPS)
    def marginal_gain(
        self,
        prev_repr: Mapping[str, Sequence[float]],
        curr_repr: Mapping[str, Sequence[float]],
        prev_entropy: float,
    ) -> float:
        gains: List[float] = []
        for layer_id, curr_vec in curr_repr.items():
            if layer_id not in prev_repr: continue
            prev_vec = prev_repr[layer_id]
            raw_gain = self.compute(prev_vec, curr_vec)
            adjusted_gain = raw_gain + (prev_entropy - self.base_entropy)
            gains.append(adjusted_gain)
        return sum(gains) / len(gains) if gains else EPS

class BabyDragonModel:
    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM_DEFAULT,
        max_layers: int = MAX_LAYERS,
        base_entropy: float = DEFAULT_BASE_ENTROPY,
    ) -> None:
        self.hidden_dim: int = hidden_dim
        self.max_layers: int = max_layers
        self.layer_representations: Dict[str, Array] = {}
        self._next_layer_id: int = 0
        self.current_entropy: float = 0.0
        self.surprise_metric: SurpriseMetric = SurpriseMetric(base_entropy=base_entropy)
    @property
    def layer_count(self) -> int: return len(self.layer_representations)
    @property
    def is_full(self) -> bool: return self.layer_count >= self.max_layers
    def distill(self, batch: Mapping[str, Sequence[float]]) -> None:
        new_representations: Dict[str, Array] = {}
        for layer_id, scores in batch.items():
            arr = Array(scores)
            if arr.sum() == 0.0: uniform_val = 1.0 / len(arr._data)
            else: uniform_val = 1.0 / arr.sum()
            new_representations[layer_id] = Array([uniform_val] * len(arr._data))
        entropy_contributions: List[float] = []
        total_weight: float = 0.0
        for rep in new_representations.values():
            ent = self.surprise_metric.entropy(rep._data)
            entropy_contributions.append(ent)
            total_weight += rep.sum()
        if total_weight > 0.0:
            weighted_entropy = sum(
                cont * (rep.sum() / total_weight) for cont, rep in zip(entropy_contributions, new_representations.values())
            )
        else: weighted_entropy = 0.0
        self.current_entropy = weighted_entropy
        self.layer_representations = new_representations
        if not self.is_full:
            entropy_threshold = 0.2
            if self.current_entropy < entropy_threshold:
                self._insert_new_layer()
    def _insert_new_layer(self) -> None:
        new_layer_id = f"layer_{self._next_layer_id}"
        self._next_layer_id += 1
        vector_size = self.hidden_dim
        uniform_vector = [1.0 / vector_size] * vector_size
        self.layer_representations[new_layer_id] = Array(uniform_vector)
        print(f"[INFO] Inserted new layer: {new_layer_id}")
        new_entropy = self.surprise_metric.entropy(uniform_vector)
        self.current_entropy = new_entropy
        if self.layer_count >= self.max_layers:
            print("[WARN] Maximum layer count reached; no further insertions allowed.")