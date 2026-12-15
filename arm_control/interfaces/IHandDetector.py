import numpy as np
from typing import Optional
from zope.interface import Interface
from arm_control.dtos.HandObservationsDTO import HandObservationsDTO

class IHandDetector(Interface):
    def detect(frame: np.ndarray) -> Optional[HandObservationsDTO]:
        """Detect hands in the given frame and return a HandObservationsDTO."""
        pass