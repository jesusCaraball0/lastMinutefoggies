"""Export an opponent-model checkpoint to ONNX for the arena.

    python -m opponent_model.export out/opponent/run1/best.pt out/opponent/run1/opponent.onnx

The arena runtime ships ONNX Runtime 1.24.2 (course README), so the bot needs
no extra dependency. Inputs: views int64 [B,W,64], moves int64 [B,W], legal bool
[B,4096]; output: logits float32 [B,4096] (illegal = -inf). The model config and
fitted temperature are stored as ONNX metadata. After export the ONNX outputs
are checked against torch on random-but-valid inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from opponent_model.dataset import MOVES, PAD, PAD_MOVE, VOCAB
from opponent_model.model import ModelConfig, OpponentModel

OPSET = 18


def example_inputs(cfg, batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    views = torch.randint(0, VOCAB - 1, (batch, cfg.window, 64), generator=g)
    views[:, :1] = PAD
    moves = torch.randint(0, MOVES, (batch, cfg.window), generator=g)
    moves[:, :1] = PAD_MOVE
    moves[:, -1] = PAD_MOVE
    legal = torch.rand(batch, MOVES, generator=g) < 0.01
    legal[:, 0] = True
    return views, moves, legal


def quantize_int8(src, dst):
    """Dynamic int8 weights (ONNX Runtime): ~3x smaller, ~1.3x faster on CPU."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    meta = onnx.load(str(src)).metadata_props
    proto = onnx.load(str(dst))
    del proto.metadata_props[:]
    proto.metadata_props.extend(meta)
    onnx.save(proto, str(dst))


def export(checkpoint, output, *, check=True):
    state = torch.load(checkpoint, map_location="cpu")
    cfg = ModelConfig(**state["config"])
    model = OpponentModel(cfg).eval()
    model.load_state_dict(state["model"])
    inputs = example_inputs(cfg)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, inputs, str(output), input_names=["views", "moves", "legal"],
                      output_names=["logits"], opset_version=OPSET, dynamo=False,
                      dynamic_axes={"views": {0: "batch"}, "moves": {0: "batch"},
                                    "legal": {0: "batch"}, "logits": {0: "batch"}})
    import onnx
    proto = onnx.load(str(output))
    for key, value in (("config", json.dumps(cfg.to_dict())),
                       ("temperature", str(float(state.get("temperature", 1.0)))),
                       ("step", str(state.get("step")))):
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(proto, str(output))
    if check:
        error = max_difference(model, output, cfg)
        if error > 1e-3:
            raise AssertionError("ONNX logits differ from torch by %g" % error)
        return error
    return None


def max_difference(model, path, cfg, batch=32):
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    views, moves, legal = example_inputs(cfg, batch, seed=1)
    with torch.no_grad():
        ref = model(views, moves, legal).numpy()
    got = session.run(None, {"views": views.numpy(), "moves": moves.numpy(), "legal": legal.numpy()})[0]
    finite = np.isfinite(ref)
    if not np.array_equal(finite, np.isfinite(got)):
        return float("inf")
    return float(np.abs(ref[finite] - got[finite]).max())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--int8", action="store_true",
                   help="also write <output stem>_int8.onnx with int8 weights")
    args = p.parse_args(argv)
    error = export(args.checkpoint, args.output)
    print("wrote %s (max |onnx - torch| = %.2e)" % (args.output, error))
    if args.int8:
        dst = args.output.with_name(args.output.stem + "_int8.onnx")
        quantize_int8(args.output, dst)
        print("wrote %s" % dst)


if __name__ == "__main__":
    main()
