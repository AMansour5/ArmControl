import pytest
import numpy as np
from dataclasses import FrozenInstanceError
from arm_control.dtos.HandObservationsDTO import HandObservationsDTO

def makeObservation(**overrides):
    fields = dict(
        landmarks_px=np.zeros((21, 2)),
        world_landmarks=np.zeros((21, 3)),
        handedness="Right",
        handedness_score=0.97,
        timestamp_s=12.5,
    )
    fields.update(overrides)
    return HandObservationsDTO(**fields)

def test_valid_observation_keeps_its_values():
    landmarks = np.arange(42, dtype=float).reshape(21, 2)
    world = np.arange(63, dtype=float).reshape(21, 3)
    obs = makeObservation(landmarks_px=landmarks, world_landmarks=world)
    assert np.array_equal(obs.landmarks_px, landmarks)
    assert np.array_equal(obs.world_landmarks, world)
    assert obs.handedness == "Right"
    assert obs.handedness_score == 0.97
    assert obs.timestamp_s == 12.5

@pytest.mark.parametrize("shape", [(20, 2), (21, 3), (21,), (2, 21), (21, 2, 1)])
def test_wrong_landmarks_px_shape_raises(shape):
    with pytest.raises(ValueError, match="landmarks_px"):
        makeObservation(landmarks_px=np.zeros(shape))

@pytest.mark.parametrize("shape", [(20, 3), (21, 2), (21,), (3, 21), (21, 3, 1)])
def test_wrong_world_landmarks_shape_raises(shape):
    with pytest.raises(ValueError, match="world_landmarks"):
        makeObservation(world_landmarks=np.zeros(shape))

def test_assigning_a_field_raises():
    obs = makeObservation()
    with pytest.raises(FrozenInstanceError):
        obs.handedness = "Left"
    with pytest.raises(FrozenInstanceError):
        obs.landmarks_px = np.ones((21, 2))

def test_stored_arrays_are_read_only():
    obs = makeObservation()
    with pytest.raises(ValueError):
        obs.landmarks_px[0, 0] = 5.0
    with pytest.raises(ValueError):
        obs.world_landmarks[0, 0] = 5.0

def test_changing_the_source_array_does_not_change_the_observation():
    source = np.zeros((21, 2))
    obs = makeObservation(landmarks_px=source)
    source[0, 0] = 99.0
    assert obs.landmarks_px[0, 0] == 0.0

def test_the_callers_array_stays_writable():
    source = np.zeros((21, 2))
    makeObservation(landmarks_px=source)
    source[0, 0] = 1.0          # must not raise: only the stored copy is locked
    assert source[0, 0] == 1.0

def test_lists_and_integers_are_stored_as_float_arrays():
    obs = makeObservation(landmarks_px=[[1, 2]] * 21, world_landmarks=[[1, 2, 3]] * 21)
    assert isinstance(obs.landmarks_px, np.ndarray)
    assert obs.landmarks_px.dtype == float
    assert obs.world_landmarks.dtype == float
    assert obs.landmarks_px.shape == (21, 2)

def test_comparing_observations_does_not_raise():
    a = makeObservation()
    b = makeObservation()
    assert a is a
    assert a is not b            # identity comparison, no "ambiguous truth value" error