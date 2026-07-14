from enum import auto

import torch
import torch.nn as nn
import numpy as np

class Autoencoder(nn.Module):

    def __init__(self, num_layers=3, hidden_channels=3, kernel_size=3, stride=1, padding=1, hidden_activation=nn.ReLU, output_activation=nn.Sigmoid):
        super().__init__()
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation

        self.enc_layers = []
        # input layer
        self.enc_layers.append(nn.Conv2d(in_channels=3, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
        self.enc_layers.append(hidden_activation())
        # hidden layers
        for i in range(1, num_layers-1):
            self.enc_layers.append(nn.Conv2d(in_channels=hidden_channels, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
            self.enc_layers.append(hidden_activation())
        # output layer
        self.enc_layers.append(nn.Conv2d(in_channels=hidden_channels, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
        self.enc_layers.append(hidden_activation())
        self.encoder = nn.Sequential(*self.enc_layers)

        self.dec_layers = []
        # input layer
        self.dec_layers.append(nn.ConvTranspose2d(in_channels=hidden_channels, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
        self.dec_layers.append(hidden_activation())
        # hidden layer
        for i in range(1, num_layers-1):
            self.dec_layers.append(nn.ConvTranspose2d(in_channels=hidden_channels, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
            self.dec_layers.append(hidden_activation())
        # output layer
        self.dec_layers.append(nn.ConvTranspose2d(in_channels=hidden_channels, out_channels=3, kernel_size=kernel_size, padding=padding, stride=stride))
        self.dec_layers.append(output_activation())
        self.decoder = nn.Sequential(*self.dec_layers)
        
    def forward_with_features(self, x):
        features = []
        for layer in self.encoder:
            x = layer(x)
            if isinstance(layer, (self.hidden_activation, self.output_activation)):
                features.append(x)

        for layer in self.decoder:
            x = layer(x)
            if isinstance(layer, (self.hidden_activation, self.output_activation)):
                features.append(x)

        return x, features
        

if __name__=="__main__":
    autoencoder = Autoencoder()
    test_input = torch.randn(size=(100, 3, 480, 640))
    output, features = autoencoder.forward_with_features(test_input)
    print(output.shape)
