import pathlib, numpy as np, cv2, ultralytics
from ultralytics import YOLO
m = YOLO("yolo11n.pt")
print("onnx:", m.export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=True))
# 1080p NV12 test frame from the bundled sample image
src = pathlib.Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
img = cv2.resize(cv2.imread(str(src)), (1920, 1080), interpolation=cv2.INTER_CUBIC)
i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)          # Y plane then U then V
y = i420[:1080]; u = i420[1080:1080 + 270].reshape(540, 960); v = i420[1080 + 270:].reshape(540, 960)
uv = np.stack([u, v], axis=-1).reshape(540, 1920)          # interleave to NV12
np.concatenate([y, uv]).tofile("frame_1920x1080.nv12")
cv2.imwrite("frame_1920x1080.png", img)
r = m(img, imgsz=640, verbose=False)[0]
print("reference detections:", [(m.names[int(c)], round(float(s), 2)) for c, s in zip(r.boxes.cls, r.boxes.conf)])
