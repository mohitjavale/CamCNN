from cameraStream import CameraStream 
from visualizer import Visualizer
from autoencoder import Autoencoder

import torch.optim as optim
import torch.nn as nn

device = 'cuda'
num_layers = 5
hidden_channels = 3
kernel_size = 5
stride = 1
padding = 1

cam = CameraStream(width=320, height=240)
vis = Visualizer()
autoencoder = Autoencoder(num_layers=num_layers, hidden_channels=hidden_channels, kernel_size=kernel_size, stride=stride, padding=padding, hidden_activation=nn.SiLU, output_activation=nn.Sigmoid).to(device)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=autoencoder.parameters(), lr=1e-3)

def normalize(tensor):
    return (tensor - tensor.min())/(tensor.max()-tensor.min() + 1e-6)
    # return tensor*10

print(autoencoder.encoder)
print(autoencoder.decoder)
mode = "eval"

while True:
    current_frame = cam.get_frame().to(device)
    output, features = autoencoder.forward_with_features(current_frame)
    norm_features = [normalize(f) for f in features]
    # print(output.min(), output.max())

    encoder_frames = [current_frame, *norm_features[:num_layers]]
    decoder_frames = [*norm_features[num_layers-1:-1], output]
    frame_grid = [encoder_frames, decoder_frames]
    vis.render(frame_grid)

    loss = loss_fn(current_frame, output)
    if mode=="train":
        print(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    keys = vis.get_keys()
    if "q" in keys:
        break
    if "d" in keys:
        import ipdb; ipdb.set_trace()
    if "e" in keys:
        mode = "eval"
        print('Switching to eval mode')
    if "t" in keys:
        mode = "train"
        print('Switching to train mode')
