from arm_control.dtos.CameraInterinsicDTO import CameraInterinsicDTO

def test_camera_interinsic_dto():
    dto = CameraInterinsicDTO(fx=1.0, fy=2.0, cx=3.0, cy=4.0, image_width=640, image_height=480, distortion_coeffs=[0.1, 0.2, 0.3, 0.4])
    assert dto.fx == 1.0
    assert dto.fy == 2.0
    assert dto.cx == 3.0
    assert dto.cy == 4.0
    assert dto.image_width == 640
    assert dto.image_height == 480
    assert dto.distortion_coeffs == [0.1, 0.2, 0.3, 0.4]
    assert dto.__dict__ == {"fx": 1.0, "fy": 2.0, "cx": 3.0, "cy": 4.0, "image_width": 640, "image_height": 480, "distortion_coeffs": [0.1, 0.2, 0.3, 0.4]}