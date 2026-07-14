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

max_memory = 100
memory_y = []
memory_n = []

cam = CameraStream(width=width, height=height)
vis = Visualizer()
classifier = Classifier(num_layers=num_layers, hidden_channels=hidden_channels, kernel_size=kernel_size, stride=stride, padding=padding, hidden_activation=nn.ReLU, output_activation=nn.Sigmoid, height=height, width=width).to(device)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=classifier.parameters(), lr=1e-3, weight_decay=1e-4)

def normalize(tensor):
    tensor = torch.clamp(tensor, min=0.0)
    max_val = torch.clamp(tensor.max(), min=0.9)
    return tensor/max_val
    # return (tensor - tensor.min())/(tensor.max()-tensor.min() + 1e-6)

print(classifier.feature_extractor)
print(classifier.head)
mode = "eval"

while True:
    current_frame = cam.get_frame().to(device)
    with torch.no_grad():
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
 


    if mode == "y":
        memory_y.append(current_frame.detach())
        if len(memory_y) > max_memory:
            memory_y.pop(0)

    if mode == "n":
        memory_n.append(current_frame.detach())
        if len(memory_n) > max_memory:
            memory_n.pop(0)

    if mode in ["y", "n"]:
        if len(memory_y)!=max_memory or len(memory_n)!= max_memory:
            print(f'filling buffers: y = {len(memory_y)} n  = {len(memory_n)}')
            pass
        else:
            print(output.item())            
            batch_x = torch.stack(memory_y + memory_n)
            targets_y = torch.ones(len(memory_y), 1, dtype=torch.float32)
            targets_n = torch.zeros(len(memory_n), 1, dtype=torch.float32)
            batch_targets = torch.cat([targets_y, targets_n]).to(device)
            batch_output, _ = classifier.forward_with_features(batch_x)
            loss = loss_fn(batch_output, batch_targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
            optimizer.step()


    # if mode =="train":
    #     pass
    
    keys = vis.get_keys()
    if "q" in keys:
        break
    if "d" in keys:
        import ipdb; ipdb.set_trace()
    if "e" in keys:
        mode = "eval"
        print('eval mode')
    if "t" in keys:
        mode = "train"
        print('train mode')
    if "y" in keys:
        mode = "y"
        print('collecting for positive sample')
    if "n" in keys:
        mode = "n"
        print('collecting for negative sample')

