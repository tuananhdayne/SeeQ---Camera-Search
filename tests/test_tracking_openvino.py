"""Optional real-weight parity check for the deployed FP32 OSNet artifact."""

import numpy as np
import pytest
import torch

from src.tracking.download_osnet_ain import DEFAULT_WEIGHTS
from src.tracking.export_osnet_openvino import DEFAULT_OPENVINO_MODEL
from src.tracking.osnet_reid import OpenVINOOSNetAINEncoder, OSNetAINEncoder


@pytest.mark.skipif(not DEFAULT_WEIGHTS.is_file() or not DEFAULT_OPENVINO_MODEL.is_file(),
                    reason="Explicitly installed/exported model artifacts are required")
def test_real_fp32_backend_preserves_preprocessing_embeddings_and_releases_session():
    torch.set_num_threads(2)
    reference = OSNetAINEncoder(DEFAULT_WEIGHTS, device="cpu", batch_size=2)
    optimized = OpenVINOOSNetAINEncoder(DEFAULT_OPENVINO_MODEL, threads=2, batch_size=2)
    try:
        assert optimized.compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name() == "f32"
        image = np.random.default_rng(7).integers(0, 256, (300, 300, 3), dtype=np.uint8)
        boxes = [[0, 0, 100, 280], [100, 10, 230, 300], [20, 20, 90, 220], [0, 0, 10, 20]]
        confidences = [0.9, 0.95, 0.85, 0.9]
        expected = reference.encode_boxes(image, boxes, confidences)
        actual = optimized.encode_boxes(image, boxes, confidences)
        assert actual[-1] is None and expected[-1] is None
        for left, right in zip(expected[:3], actual[:3], strict=True):
            assert left.shape == right.shape == (512,)
            assert float(np.dot(left, right)) > 0.99999
        assert optimized.core.get_property("CACHE_DIR") == ""
    finally:
        reference.close()
        optimized.close()
    assert optimized.request is None and optimized.compiled is None and optimized.core is None
    with pytest.raises(RuntimeError, match="closed"):
        optimized.infer_batch(np.zeros((1, 3, 256, 128), dtype=np.float32))
