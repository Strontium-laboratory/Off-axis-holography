import sys
import numpy as np
import PyCapture2

bus = PyCapture2.BusManager()
if bus.getNumOfCameras() == 0:
    sys.exit("No camera detected")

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

# Send the array through stdout in binary .npy format.
# Do NOT print() anything else to stdout, or it will corrupt the data.
np.save(sys.stdout.buffer, data)
sys.stdout.buffer.flush()