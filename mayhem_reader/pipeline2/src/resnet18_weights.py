"""Load ImageNet ResNet18 weights into torchvision's resnet18.

download.pytorch.org is blocked here, so the weights come from the ONNX model zoo on
GitHub (resnet18-v1-7.onnx, trained on ImageNet). Its layer names follow MXNet Gluon,
so this file maps them onto torchvision's names. check() runs the same image through
ONNX Runtime and the converted model and confirms the outputs agree.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, onnx, torch
from onnx import numpy_helper
from torchvision.models import resnet18

PREFIX = "resnetv15_"

def _bn(sd, w, tname, oname):
    sd[f"{tname}.weight"] = w[f"{oname}_gamma"]; sd[f"{tname}.bias"] = w[f"{oname}_beta"]
    sd[f"{tname}.running_mean"] = w[f"{oname}_running_mean"]; sd[f"{tname}.running_var"] = w[f"{oname}_running_var"]

def state_dict_from_onnx(path: Path) -> dict:
    w = {i.name[len(PREFIX):]: torch.from_numpy(numpy_helper.to_array(i).copy())
         for i in onnx.load(str(path)).graph.initializer}
    sd = {"conv1.weight": w["conv0_weight"], "fc.weight": w["dense0_weight"], "fc.bias": w["dense0_bias"]}
    _bn(sd, w, "bn1", "batchnorm0")
    for s in range(1, 5):
        st = f"stage{s}_"
        # stage 1 has no downsample, so its convs are numbered 0..3; later stages use 2 for it
        order = [0, 1, 2, 3] if s == 1 else [0, 1, 3, 4]
        for b, (c_a, c_b) in enumerate([(order[0], order[1]), (order[2], order[3])]):
            t = f"layer{s}.{b}."
            sd[t + "conv1.weight"] = w[f"{st}conv{c_a}_weight"]; _bn(sd, w, t + "bn1", f"{st}batchnorm{c_a}")
            sd[t + "conv2.weight"] = w[f"{st}conv{c_b}_weight"]; _bn(sd, w, t + "bn2", f"{st}batchnorm{c_b}")
        if s > 1:
            t = f"layer{s}.0.downsample."
            sd[t + "0.weight"] = w[f"{st}conv2_weight"]; _bn(sd, w, t + "1", f"{st}batchnorm2")
    return sd

def imagenet_resnet18(path: Path) -> torch.nn.Module:
    net = resnet18(weights=None)
    missing, unexpected = net.load_state_dict(state_dict_from_onnx(path), strict=False)
    assert not unexpected and all("num_batches_tracked" in m for m in missing), (missing, unexpected)
    return net

def check(path: Path) -> float:
    import onnxruntime as ort
    x = np.random.default_rng(0).normal(size=(2, 3, 224, 224)).astype(np.float32)
    ref = ort.InferenceSession(str(path)).run(None, {"data": x})[0]
    out = imagenet_resnet18(path).eval()(torch.from_numpy(x)).detach().numpy()
    return float(np.abs(out - ref).max() / np.abs(ref).max())

if __name__ == "__main__":
    import sys
    print("max relative difference vs ONNX Runtime:", check(Path(sys.argv[1])))
