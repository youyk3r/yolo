# -*- coding: utf-8 -*-
import os
import sys

from typing import List
from dataclasses import dataclass
from rknn.api import RKNN


@dataclass
class ModelConfig:
    #basic path
    onnx_path: str = "./runs/detect/stage4-E19-P4-CMA-R4-learnable-channel-weight-P5-ASPP-R3-learnable-scalar/weights/E19_P4_R4_P5_R3_best.onnx"
    output_path: str = "./runs/detect/stage4-E19-P4-CMA-R4-learnable-channel-weight-P5-ASPP-R3-learnable-scalar/weights/E19_P4_R4_P5_R3_best_uint8_sigmoid.rknn"
    dataset_path: str = "./datasets/M3FD_6ch//images/test_nchw/datasets.txt"#标签路径
    verbose_file: str = "./runs/convert_log/convert.log"#verbose则null 日志谢信息文件路径
    #平台与量化
    platform: str = "rk3588"
    do_quant: bool = True
    
    # --- 预处理参数 ---
    
    # --- 高级构建参数 ---
    optimization_level: int = 3#模型优化等级，默认值为3，值为0关闭所有优化选项
    verbose: bool = True
    dtype: str = "u8"
    @property
    def check_do_quant(self) -> bool:
        "Check whether need quant"
        return self.dtype in ("i8", "u8")

    def validate(self):
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(f"Cant find the onnx model: {self.onnx_path}")
        if self.do_quant and not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"The quant model need the dataset docutment: {self.dataset_path}")
        print(f"Chech pass: Platform={self.platform}, Model={self.dtype}")



def main():
    print("--> 1. Start config")

    config = ModelConfig(
        platform="rk3588",
        dtype="u8",
        # onnx_path=config.onnx_path,
        # output_path=config.output,
    )

    config.validate()

    rknn = RKNN(verbose=config.verbose, verbose_file=config.verbose_file)

    ret = rknn.config(
        mean_values=[[0, 0, 0, 0, 0, 0]],
        std_values=[[255, 255, 255, 255, 255, 255]],
        target_platform=config.platform,
        optimization_level=config.optimization_level,
        quantized_dtype="asymmetric_quantized-8",  # 明确量化类型
        quantized_algorithm="normal",
        quantized_method="channel",
    )
    if ret != 0:#model 配置失败处理函数
        raise RuntimeError("RKNN config failed")

    ret = rknn.load_onnx(model=config.onnx_path,outputs=['/model.23/Concat_2_output_0', '/model.23/Sigmoid_output_0'])
    if ret != 0:#model 加载失败处理函数
        raise RuntimeError("Load ONNX failed")

    ret = rknn.build(
        do_quantization=config.do_quant,
        dataset=config.dataset_path
    )
    if ret != 0:#model build失败处理函数
        raise RuntimeError("Build RKNN failed")

    ret = rknn.export_rknn(config.output_path)
    if ret != 0:#model 导出失败处理函数
        raise RuntimeError("Export RKNN failed")

    rknn.release()
    print(f"Convert finished: {config.output_path}")


if __name__ == "__main__":
    main()
