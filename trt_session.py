"""把 run_trt.py 的步骤包成一个类，用法和 onnxruntime 的 session 一样。"""

import cupy as cp
import tensorrt as trt

RUNTIME = trt.Runtime(trt.Logger(trt.Logger.WARNING))  # 所有引擎共用一个


class TrtSession:
    def __init__(self, path):
        """path：引擎文件。读引擎、准备显存只做一次，所以放在构造函数里。"""
        with open(path, "rb") as f:
            self.engine = RUNTIME.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"读引擎失败：{path}")
        self.context = self.engine.create_execution_context()
        self.x_gpu = cp.empty((1, 3, 640, 640), dtype=cp.float32)
        self.out_gpu = cp.empty((1, 8, 8400), dtype=cp.float32)
        self.context.set_tensor_address("images", self.x_gpu.data.ptr)
        self.context.set_tensor_address("output0", self.out_gpu.data.ptr)
        self.stream = cp.cuda.Stream()

    def run(self, names, inputs):
        """和 session.run(None, {"images": x}) 一样，返回列表，里面只有一个输出。"""
        self.x_gpu.set(inputs["images"])  # 内存 → 显存，写进已有的位置
        cp.cuda.get_current_stream().synchronize()  # 等图片复制完再开始算
        if not self.context.execute_async_v3(self.stream.ptr):
            raise RuntimeError("执行失败")
        self.stream.synchronize()
        return [cp.asnumpy(self.out_gpu)]
