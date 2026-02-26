"""memory.py - Spike memory implementation for SNN accelerator simulation."""

from typing import List, Optional

MEMORY_CAPACITY: int = 1024


class SpikeMemory:
    """
    Fixed-size container for spike values.

    Parameters
    ----------
    capacity : int
        Maximum number of spike entries that can be stored.
    dtype : str, optional
        Desired data type (currently only ``"float32"`` is supported).
        The class stores values as Python ``float`` regardless of the
        ``dtype`` argument, but the argument is kept for API compatibility.
    """

    def __init__(self, capacity: int, dtype: str = "float32") -> None:
        """
        Initialize the spike memory.

        Parameters
        ----------
        capacity : int
            Size of the memory buffer.
        dtype : str, optional
            Data type specifier; accepted value is ``"float32"``.
        """
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity: int = capacity
        self._dtype: str = dtype
        self._data: List[Optional[float]] = [None] * capacity

    def store_spike(self, index: int, value: float) -> None:
        """
        Store a spike value at the given index.

        Parameters
        ----------
        index : int
            Position in the memory buffer.
        value : float
            Spike magnitude to store.
        """
        if not (0 <= index < self.capacity):
            raise IndexError(f"index {index} out of range for capacity {self.capacity}")
        self._data[index] = float(value)

    def retrieve_spike(self, index: int) -> Optional[float]:
        """
        Retrieve the spike value stored at the given index.

        Parameters
        ----------
        index : int
            Position in the memory buffer.

        Returns
        -------
        Optional[float]
            The stored spike value, or ``None`` if the slot is empty or the
            index is out of range.
        """
        if not (0 <= index < self.capacity):
            return None
        return self._data[index]

    def get_all_spikes(self) -> List[float]:
        """
        Return a list of all stored spike values.

        Returns
        -------
        List[float]
            A shallow copy of the internal storage where empty slots are
            represented as ``0.0`` to maintain a ``float`` type.
        """
        return [v if v is not None else 0.0 for v in self._data]