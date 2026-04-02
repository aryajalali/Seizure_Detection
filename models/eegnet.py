import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):

    SAMPLING_RATE = 256

    def __init__(
        self,
        num_channels: int = 128,
        num_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(1, F1, (1, 127), padding='same', bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)

        self.depthwise = nn.Conv2d(F1, F1 * D, (num_channels, 1), groups=F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(F1 * D)
        self.avgpool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout)

        self.separable = nn.Conv2d(F1 * D, F1 * D, (1, 31), padding='same', groups=F1 * D, bias=False)
        self.pointwise = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.avgpool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout)

        self.classifier = nn.LazyLinear(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwise(x)
        x = self.batchnorm2(x)
        x = F.elu(x)
        x = self.avgpool1(x)
        x = self.dropout1(x)

        x = self.separable(x)
        x = self.pointwise(x)
        x = self.batchnorm3(x)
        x = F.elu(x)
        x = self.avgpool2(x)
        x = self.dropout2(x)

        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        return x


# from typing import List, Optional
# import torch

# class EEGNet(torch.nn.Module):
#     def __init__(
#         self,
#         size_input: int = 512,           # e.g., sampling_rate * window_size
#         size_output: int = 2,             # Number of classes
#         bias: bool = False,
#         n_spectral: int = 26,             # Number of temporal filters (F1)
#         n_spatial: int = 16,              # Depth multiplier (D)
#         n_pointwise: int = 20,           # Separable conv filters (F2)
#         n_channels: int = 64,            # Number of EEG electrodes
#         prob_dropout: float = 0.5,
#         hidden_activation: str = "elu",
#         initialization: str = "xavier",
#     ) -> None:
#         super().__init__()

#         self.size_input = size_input
#         self.size_output = size_output
#         self.bias = bias
#         self.n_spectral = n_spectral
#         self.n_spatial = n_spatial
#         self.n_pointwise = n_pointwise
#         self.n_channels = n_channels
#         self.prob_dropout = prob_dropout
#         self.hidden_activation = hidden_activation
#         self.initialization = initialization

#         self.create_network()

#     def create_network(self) -> None:
#         sequential: List[torch.nn.Module] = []

#         # EEGNet usually performs two 8x downsampling steps (8 * 8 = 64)
#         n_features = self.size_input // 64 

#         block1_kernel = 128 - 1 
#         block2_kernel = 16 - 1 

#         # --- Block 1: Temporal Conv + Depthwise Conv ---
#         sequential.append(
#             torch.nn.ReflectionPad2d(((block1_kernel) // 2, block1_kernel - (block1_kernel) // 2, 0, 0))
#         )
#         # Temporal Convolution
#         sequential.append(torch.nn.Conv2d(1, self.n_spectral, (1, 128), bias=False))
#         sequential.append(torch.nn.BatchNorm2d(self.n_spectral, momentum=0.01, eps=0.001))
        
#         # Depthwise Convolution
#         sequential.append(
#             torch.nn.Conv2d(
#                 self.n_spectral,
#                 self.n_pointwise * self.n_spectral,
#                 (self.n_channels, 1),
#                 groups=self.n_spectral,
#                 bias=False,
#             )
#         )
#         sequential.append(torch.nn.BatchNorm2d(self.n_pointwise * self.n_spectral, momentum=0.01, eps=0.001))
#         sequential.append(torch.nn.ELU() if self.hidden_activation == "elu" else torch.nn.ReLU())
#         sequential.append(torch.nn.AvgPool2d((1, 8)))
#         sequential.append(torch.nn.Dropout(p=self.prob_dropout))

#         # --- Block 2: Separable Conv ---
#         sequential.append(
#             torch.nn.ZeroPad2d(((block2_kernel) // 2, block2_kernel - (block2_kernel) // 2, 0, 0))
#         )
#         # Depthwise
#         sequential.append(
#             torch.nn.Conv2d(
#                 self.n_pointwise * self.n_spectral,
#                 self.n_pointwise * self.n_spectral,
#                 (1, 16),
#                 groups=self.n_pointwise * self.n_spectral,
#                 bias=True,
#             )
#         )
#         # Pointwise
#         sequential.append(
#             torch.nn.Conv2d(
#                 self.n_pointwise * self.n_spectral,
#                 self.n_pointwise, # Changed to match common EEGNet architectures
#                 (1, 1),
#                 bias=False,
#             )
#         )
#         sequential.append(torch.nn.BatchNorm2d(self.n_pointwise, momentum=0.01, eps=0.001))
#         sequential.append(torch.nn.ELU() if self.hidden_activation == "elu" else torch.nn.ReLU())
#         sequential.append(torch.nn.AvgPool2d((1, 8)))
#         sequential.append(torch.nn.Dropout(p=self.prob_dropout))

#         # --- Fully connected block ---
#         sequential.append(torch.nn.Flatten())
        
#         # Calculate final linear input features dynamically
#         # Note: Depending on your exact layer setup, you might need to adjust this math
#         final_input_dims = self.n_pointwise * n_features
        
#         sequential.append(
#             # torch.nn.Linear(final_input_dims, self.size_output, bias=True)
#             torch.nn.LazyLinear(self.size_output, bias=True)
#         )

#         self.sequential = torch.nn.Sequential(*sequential)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # Standard PyTorch Conv2d expects [Batch, Channel, Height, Width]
#         # EEG data is usually [Batch, Electrodes, Time], so we add the 1-channel dim
#         if x.ndim == 3:
#             x = x.unsqueeze(1) 
#         return self.sequential(x)