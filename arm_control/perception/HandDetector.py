import cv2
import numpy as np
import mediapipe as mp
from arm_control.utils.Configurator import Configurator
from arm_control.interfaces.IHandDetector import IHandDetector
from arm_control.dtos.HandObservationsDTO import HandObservationsDTO

class HandDetector(IHandDetector):
    def __init__(self):
        self.config = Configurator().fetchData(Configurator.TRACKER)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=self.config.get("max_hands", 1),
            min_detection_confidence=self.config.get("detection_confidence", 0.5),
            min_tracking_confidence=self.config.get("tracking_confidence", 0.5),
        )

    def detect(self, frame: np.ndarray) -> HandObservationsDTO:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        hand_landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmark in results.multi_hand_landmarks:
                hand_landmarks.append(hand_landmark)
        return HandObservationsDTO(hand_landmarks=hand_landmarks)

    def close(self):
        self.hands.close()
