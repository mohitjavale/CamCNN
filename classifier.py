import torch
import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, num_layers=5, hidden_channels=16, kernel_size=3, stride=1, padding=1, hidden_activation=nn.ReLU, output_activation=nn.Sigmoid, height=240, width=320):
        super().__init__()
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation

        layers = []
        in_c = 3
        
        # Build hidden layers with Pooling
        for _ in range(num_layers):
            layers.append(nn.Conv2d(in_channels=in_c, out_channels=hidden_channels, kernel_size=kernel_size, padding=padding, stride=stride))
            layers.append(hidden_activation())
            layers.append(nn.MaxPool2d(kernel_size=2)) # <--- CRITICAL for learning shapes
            in_c = hidden_channels

        self.feature_extractor = nn.Sequential(*layers)
        
        # Adaptive pooling cleanly bridges Conv layers to Linear layers
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # Squashes spatial dimensions to 1x1
            nn.Flatten(),
            nn.Linear(hidden_channels, 1),
            output_activation()
        )

    def forward_with_features(self, x):
        features = []
        
        # Pass through Conv layers to get heatmaps
        for layer in self.feature_extractor:
            x = layer(x)
            if isinstance(layer, self.hidden_activation):
                features.append(x)
                
        # Pass through classification head
        output = self.head(x)
        
        return output, features

if __name__=="__main__":
    width = 320
    height = 240
    num_layers = 5
    hidden_channels = 16 # Increased default to 16
    kernel_size = 5
    stride = 1
    padding = 1
    
    classifier = Classifier(num_layers=num_layers, hidden_channels=hidden_channels, kernel_size=kernel_size, stride=stride, padding=padding, height=height, width=width)
    print(classifier)
    
    test_input = torch.randn(size=(16, 3, height, width))
    output, features = classifier.forward_with_features(test_input)
    print(f"Output shape: {output.shape}")