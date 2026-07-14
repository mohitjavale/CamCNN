import cv2
import torch

class CameraStream:
    def __init__(self, width=640, height=480):
        self.cap = cv2.VideoCapture(0)
        self.width = width
        self.height = height

    def get_frame(self):
        ret, frame = self.cap.read()
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        tensor = torch.tensor(frame).float().permute(2,0,1)
        return tensor

    def release(self):
        self.cap.release()


if __name__=="__main__":
    cam = CameraStream()
    frame = cam.get_frame()
    print(frame.shape)
    
