import numpy as np
from typing import Optional
from zope.interface import Interface
from arm_control.dtos.HandObservationsDTO import HandObservationsDTO

class IHandDetector(Interface):
    def detect(frame: np.ndarray) -> Optional[HandObservationsDTO]:
        """Detect one hand in a BGR frame. Return its observation, or None if no hand is found."""
        pass
    
    def close():
        """Release the detector's resources."""