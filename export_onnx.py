#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export ./model/Fusion/fusion_model.pth to ONNX.

Default command:
    python export_onnx.py

Common command:
    python export_onnx.py --model-path ./model/Fusion/fusion_model.pth --output ./model/Fusion/fusion_model.onnx
    python export_onnx.py --model-path ./net_g_20000.pth --output ./net_g_20000.onnx
Precision examples:
    python export_onnx.py --precision fp32
    python export_onnx.py --precision fp16 --output ./model/Fusion/fusion_model_fp16.onnx
    python export_onnx.py --precision int8 --output ./model/Fusion/fusion_model_int8.onnx
"""

import argparse
import os


def make_export_wrapper(model):
    import torch.nn as nn

    class FusionOutputWrapper(nn.Module):
        def __init__(self, wrapped_model):
            super(FusionOutputWrapper, self).__init__()
            self.model = wrapped_model

        def forward(self, image_vis, image_ir):
            return self.model(image_vis, image_ir)

    return FusionOutputWrapper(model)

#解析命令行参数，加载模型权重，构建模型实例，并将其包装在一个输出适配器中，以便于ONNX导出。
def parse_args():
    parser = argparse.ArgumentParser(description="Export SeAFusion FusionNet fusion_model.pth to ONNX")
    parser.add_argument("--model-path", type=str, default="./model/Fusion/fusion_model.pth")  # 设置默认模型路径
    parser.add_argument("--output", type=str, default="./model/Fusion/fusion_model.onnx")  # 设置默认输出路径
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--gpu", type=int, default=-1, help="GPU id. Use -1 for CPU.")
    parser.add_argument(
        "--precision",
        type=str,
        default="fp32",
        choices=("fp32", "fp16", "int8"),
        help=(
            "Output ONNX precision. fp32 exports the original model; fp16 converts "
            "the ONNX graph to float16; int8 applies ONNX Runtime dynamic "
            "quantization."
        ),
    )
    parser.add_argument(
        "--int8-weight-type",
        type=str,
        default="qint8",
        choices=("qint8", "quint8"),
        help="Weight type used when --precision int8.",
    )
    parser.add_argument(
        "--dynamic-shape",
        action="store_true",
        help="Export dynamic batch/height/width axes for both inputs.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip onnx.checker validation after export.",
    )
    return parser.parse_args()


def load_checkpoint(path, device):
    import torch

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a state_dict or contain key 'state_dict'.")
    return {key.replace("module.", ""): value for key, value in checkpoint.items()}


def build_model(device):
    from FusionNet import FusionNet

    model = FusionNet(output=1)
    return model.to(device)


def convert_onnx_to_fp16(input_path, output_path):
    try:
        import numpy as np
        import onnx
        from onnx import TensorProto, numpy_helper
    except ImportError as exc:
        raise RuntimeError(
            "FP16 conversion needs packages 'onnx' and 'numpy'. "
            "Install them first, or export with --precision fp32."
        ) from exc

    model = onnx.load(input_path)

    for initializer in model.graph.initializer:
        if initializer.data_type == TensorProto.FLOAT:
            array = numpy_helper.to_array(initializer).astype(np.float16)
            initializer.CopyFrom(numpy_helper.from_array(array, initializer.name))

    for node in model.graph.node:
        for attr in node.attribute:
            if attr.HasField("t") and attr.t.data_type == TensorProto.FLOAT:
                array = numpy_helper.to_array(attr.t).astype(np.float16)
                attr.t.CopyFrom(numpy_helper.from_array(array, attr.t.name))

            for index, tensor in enumerate(attr.tensors):
                if tensor.data_type == TensorProto.FLOAT:
                    array = numpy_helper.to_array(tensor).astype(np.float16)
                    attr.tensors[index].CopyFrom(numpy_helper.from_array(array, tensor.name))

    def set_fp16_value_info(value_infos):
        for value_info in value_infos:
            tensor_type = value_info.type.tensor_type
            if tensor_type.elem_type == TensorProto.FLOAT:
                tensor_type.elem_type = TensorProto.FLOAT16

    set_fp16_value_info(model.graph.input)
    set_fp16_value_info(model.graph.output)
    set_fp16_value_info(model.graph.value_info)

    onnx.save(model, output_path)


def quantize_onnx_to_int8(input_path, output_path, weight_type):
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError(
            "INT8 export needs 'onnxruntime'. Install onnxruntime first, "
            "or export with --precision fp32/--precision fp16."
        ) from exc

    quant_type = QuantType.QInt8 if weight_type == "qint8" else QuantType.QUInt8
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=quant_type,
    )


def validate_onnx(path):
    try:
        import onnx  # type: ignore[import-not-found]

        onnx_model = onnx.load(path)
        onnx.checker.check_model(onnx_model)
        print("ONNX checker: OK")
    except ImportError:
        print("ONNX checker skipped: package 'onnx' is not installed.")


def check_precision_dependencies(precision):
    if precision == "fp16":
        try:
            import numpy  # noqa: F401
            import onnx  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "FP16 export needs packages 'onnx' and 'numpy'. "
                "Install them first, or export with --precision fp32."
            ) from exc
    elif precision == "int8":
        try:
            import onnxruntime  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "INT8 export needs package 'onnxruntime'. Install it first, "
                "or export with --precision fp32/--precision fp16."
            ) from exc


def main():
    args = parse_args()

    check_precision_dependencies(args.precision)

    import torch

    if not os.path.exists(args.model_path):
        raise FileNotFoundError("Model checkpoint not found: {}".format(args.model_path))

    device = torch.device("cpu")
    if args.gpu >= 0:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but --gpu {} was requested.".format(args.gpu))
        device = torch.device("cuda:{}".format(args.gpu))

    model = build_model(device)
    state_dict = load_checkpoint(args.model_path, device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        print("State dict load warning:")
        if missing_keys:
            print("  Missing keys: {}".format(missing_keys))
        if unexpected_keys:
            print("  Unexpected keys: {}".format(unexpected_keys))
    model.eval()

    export_model = make_export_wrapper(model)
    export_model.eval()

    dummy_vis = torch.randn(args.batch_size, 1, args.height, args.width, device=device)
    dummy_ir = torch.randn(args.batch_size, 1, args.height, args.width, device=device)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    export_output = args.output
    temp_fp32_output = None
    if args.precision != "fp32":
        temp_fp32_output = args.output + ".fp32_tmp.onnx"
        export_output = temp_fp32_output

    input_names = ["image_vis", "image_ir"]
    output_names = ["out"]

    dynamic_axes = None
    if args.dynamic_shape:
        dynamic_axes = {
            "image_vis": {0: "batch", 2: "height", 3: "width"},
            "image_ir": {0: "batch", 2: "height", 3: "width"},
            "out": {0: "batch", 2: "height", 3: "width"},
        }

    print("Exporting checkpoint: {}".format(args.model_path))
    print("ONNX output: {}".format(args.output))
    print("Precision: {}".format(args.precision))
    print("Input shape: image_vis/image_ir NCHW = ({}, 1, {}, {})".format(args.batch_size, args.height, args.width))
    print("Device: {}".format(device))

    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (dummy_vis, dummy_ir),
            export_output,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    if args.precision == "fp16":
        print("Converting ONNX graph to FP16...")
        convert_onnx_to_fp16(export_output, args.output)
    elif args.precision == "int8":
        print("Applying ONNX Runtime dynamic INT8 quantization...")
        quantize_onnx_to_int8(export_output, args.output, args.int8_weight_type)

    if temp_fp32_output and os.path.exists(temp_fp32_output):
        os.remove(temp_fp32_output)

    if not args.skip_check:
        validate_onnx(args.output)

    print("Export finished.")


if __name__ == "__main__":
    main()
