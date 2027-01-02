"""AGRNU exports to ONNX and gives the same outputs in ONNX Runtime."""
import inspect
import warnings

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from agrnu import AGRNU, PARAM_NAMES  # noqa: E402


def test_onnx_export_matches(tmp_path):
    kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        pytest.importorskip("onnxscript")
        kwargs = dict(dynamo=True, dynamic_shapes=({0: torch.export.Dim("batch")},))
    else:  # older PyTorch: the TorchScript exporter
        kwargs = dict(dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1), AGRNU(8, unit_dim=1, norm_dim=1),
        torch.nn.Flatten(), torch.nn.Linear(8 * 6 * 6, 16), AGRNU(16), torch.nn.Linear(16, 4)).eval()
    with torch.no_grad():
        for m in model:
            if isinstance(m, AGRNU):
                for k in PARAM_NAMES:
                    getattr(m, k).add_(0.5 * torch.randn_like(getattr(m, k)))
    x = torch.randn(5, 1, 6, 6)
    path = str(tmp_path / "agrnu.onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (x,), path, input_names=["x"], output_names=["y"], **kwargs)
    onnx.checker.check_model(onnx.load(path))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for batch in (5, 11):  # the export's batch size, and another
        xb = torch.randn(batch, 1, 6, 6)
        out = sess.run(None, {"x": xb.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(out), model(xb).detach(), rtol=1e-5, atol=1e-5)
