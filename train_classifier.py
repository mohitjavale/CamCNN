from cameraStream import CameraStream 
from visualizer import Visualizer
from classifier import Classifier

import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn

device = 'cuda'
width = 320
height = 240
num_layers = 5
hidden_channels = 16
kernel_size = 5
stride = 1
padding = 1

cam = CameraStream(width=320, height=240)
vis = Visualizer()
classifier = Classifier(num_layers=num_layers, hidden_channels=hidden_channels, kernel_size=kernel_size, stride=stride, padding=padding, hidden_activation=nn.ReLU, output_activation=nn.Sigmoid, height=height, width=width).to(device)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=classifier.parameters(), lr=1e-4, weight_decay=1e-4)

def normalize(tensor):
    tensor = torch.clamp(tensor, min=0.0)
    max_val = torch.clamp(tensor.max(), min=0.1)
    return tensor/max_val
    # return (tensor - tensor.min())/(tensor.max()-tensor.min() + 1e-6)

print(classifier.feature_extractor)
print(classifier.head)
mode = "eval"

while True:
    current_frame = cam.get_frame().to(device)

    output, features = classifier.forward_with_features(current_frame.unsqueeze(0))
    norm_features = []
    for f in features:
        f_resized = F.interpolate(f, size=(height, width), mode='bilinear', align_corners=False)
        norm_features.append(normalize(f_resized.squeeze(0)))

    frame_grid = [[current_frame],[*norm_features[:-1]], [torch.ones((3, height, width))*output.item()]]
    vis.render(frame_grid)

    if mode == "eval":
        print(output.item())
        pass
    elif mode == "y":
        target_label = torch.tensor([[1.0]], dtype=torch.float32).to(device)
        loss = loss_fn(target_label, output)
        optimizer.zero_grad()
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
        loss.backward()
        optimizer.step()
        print(output.item())
    elif mode == "n":
        target_label = torch.tensor([[0.0]], dtype=torch.float32).to(device)
        loss = loss_fn(target_label, output)
        optimizer.zero_grad()
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
        loss.backward()
        optimizer.step()
        print(output.item())

    keys = vis.get_keys()
    if "q" in keys:
        break
    if "d" in keys:
        import ipdb; ipdb.set_trace()
    if "e" in keys:
        mode = "eval"
        print('eval mode')
    if "y" in keys:
        mode = "y"
        print('training for positive sample')
    if "n" in keys:
        mode = "n"
        print('training for negative sample')
