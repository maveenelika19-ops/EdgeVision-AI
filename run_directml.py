import os
import sys

os.environ["YOLO_AUTOINSTALL"] = "False"

import onnxruntime as ort

# Ultralytics checks pip distribution names before loading ONNX. The DirectML
# wheel exposes the same `onnxruntime` module but has a different distribution
# name, so bypass only that false missing-package check. Installing the regular
# onnxruntime wheel here would overwrite DirectML's GPU provider.
from ultralytics.nn.backends import onnx as ultralytics_onnx

_original_check_requirements = ultralytics_onnx.check_requirements


def directml_safe_check_requirements(requirements, *args, **kwargs):
    requirement_list = requirements if isinstance(requirements, (list, tuple, set)) else [requirements]
    if any("onnxruntime" in str(requirement).lower() for requirement in requirement_list):
        return True
    return _original_check_requirements(requirements, *args, **kwargs)


ultralytics_onnx.check_requirements = directml_safe_check_requirements

OriginalSession = ort.InferenceSession

class DirectMLSession(OriginalSession):
    def __init__(self, path_or_bytes, sess_options=None,
                 providers=None, provider_options=None, **kwargs):

        # Use the Windows DirectML GPU provider for every ONNX YOLO model
        # selected in the dashboard (Nano, Small, or Medium).
        if str(path_or_bytes).lower().endswith(".onnx"):
            sess_options = ort.SessionOptions()
            sess_options.enable_mem_pattern = False
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            provider_options = None

        super().__init__(path_or_bytes, sess_options,
                         providers, provider_options, **kwargs)
        if str(path_or_bytes).lower().endswith(".onnx"):
            print("DirectML ONNX providers:", self.get_providers())

ort.InferenceSession = DirectMLSession

from streamlit.web import cli

sys.argv = ["streamlit", "run", "app.py"]
cli.main()
