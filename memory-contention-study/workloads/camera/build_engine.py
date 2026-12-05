"""Build a TensorRT FP16 engine from an ONNX model (run inside the GPU container).

  ./run-gpu.sh -- /opt/gr00t-venv/bin/python camera/build_engine.py .deps/yolo/yolo11n.onnx build/yolo11n_fp16.engine
"""
import sys
import time

import tensorrt as trt

onnx_path, engine_path = sys.argv[1], sys.argv[2]
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)
with open(onnx_path, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i), file=sys.stderr)
        sys.exit(1)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
t = time.time()
blob = builder.build_serialized_network(network, config)
if blob is None:
    sys.exit("engine build failed")
with open(engine_path, "wb") as f:
    f.write(blob)
io = [(network.get_input(i).name, tuple(network.get_input(i).shape)) for i in range(network.num_inputs)]
io += [(network.get_output(i).name, tuple(network.get_output(i).shape)) for i in range(network.num_outputs)]
print(f"built {engine_path} ({blob.nbytes / 1e6:.1f} MB) in {time.time() - t:.0f} s, TensorRT {trt.__version__}, io {io}")
