from abc import ABC, abstractmethod
import numpy as np


class Substrate(ABC):
    @abstractmethod
    def encode(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def decode(self, image: np.ndarray) -> np.ndarray:
        ...