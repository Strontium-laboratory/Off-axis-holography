import sys
import numpy as np
import PyCapture2

out = sys.argv[1] if len(sys.argv) > 1 else "image.pgm"

bus = PyCapture2.BusManager()
if bus.getNumOfCameras() == 0:
    raise RuntimeError("No camera detected")

cam = PyCapture2.Camera()
cam.connect(bus.getCameraFromIndex(0))
cam.startCapture()
try:
    raw = cam.retrieveBuffer()
    img = raw.convert(PyCapture2.PIXEL_FORMAT.MONO16)
    data = np.array(img.getData(), dtype=np.uint8).view(np.uint16)
    data = data.reshape(img.getRows(), img.getCols())
finally:
    cam.stopCapture()
    cam.disconnect()

# Write 16-bit PGM manually (PGM 16-bit must be big-endian)
h, w = data.shape
with open(out, "wb") as f:
    f.write(b"P5\n%d %d\n65535\n" % (w, h))
    f.write(data.astype(">u2").tobytes())

print("saved", out, data.shape, data.dtype, data.min(), data.max())