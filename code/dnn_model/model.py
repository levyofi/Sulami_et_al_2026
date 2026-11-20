import torch
from torch import nn
import torch.nn.functional as F


class FullResDilatedCNN(nn.Module):
    """Full-resolution multi-scale CNN with NO downsampling.
    
    Preserves the raw 0.155 m/pixel resolution throughout all layers, allowing
    narrow midday shadow boundaries and steep edge gradients to be retained.
    
    Key Features:
    1. No downsampling anywhere: no pooling and no strided convolutions.
    2. Dilated 3x3 convolutions with rates (1, 1, 2, 4, 8, 16): expands the receptive
       field to 65 pixels (~10.1 m) while every layer still sees 0.155 m spatial detail.
    3. GroupNorm(8, width) + ReLU: stable normalization independent of batch size.
    4. FiLM (Feature-wise Linear Modulation) weather conditioning:
       A lightweight 2-layer network maps the meteorological vector to per-channel
       scale (gamma = 1 + tanh) and shift (beta) modulating the convolutional features
       multiplicatively rather than additively, preventing weather from acting as a static
       categorical flight ID.
    5. Head architecture: reads the feature vector AT the target center pixel, pooled
       spatial context (mean and max across the tile), and the raw center-pixel skip values.
    6. Size independence: operates natively on any odd spatial tile size S >= 1
       (e.g., S = 1, 21, 47, 81).
    7. Compact capacity: ~55,700 parameters (~200x fewer than ResNet-18), fundamentally
       preventing rote memorization of spatial patches.
    """

    def __init__(self, in_channels=5, n_met=8, width=32, rates=(1, 1, 2, 4, 8, 16),
                 hidden=64, film_hidden=16, pad_to_max=False, max_size=81):
        super().__init__()
        self.in_channels = in_channels
        self.n_met = n_met
        self.width = width
        self.rates = rates
        self.hidden = hidden
        self.pad_to_max = pad_to_max
        self.max_size = max_size
        self.receptive_field = 1 + 2 * sum(rates)  # 65 pixels for (1, 1, 2, 4, 8, 16)

        # Multi-scale dilated convolutional backbone
        layers = []
        c_in = in_channels
        for r in rates:
            layers.extend([
                nn.Conv2d(c_in, width, kernel_size=3, padding=r, dilation=r, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=width),
                nn.ReLU(inplace=True)
            ])
            c_in = width
        self.body = nn.Sequential(*layers)

        # FiLM network for weather conditioning
        if n_met > 0:
            self.film = nn.Sequential(
                nn.Linear(n_met, film_hidden),
                nn.Tanh(),
                nn.Linear(film_hidden, 2 * width)
            )
            # Initialize FiLM to identity transform at start
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)
        else:
            self.film = None

        # Regression head:
        # Inputs:
        #   - Center pixel feature: width (32)
        #   - Spatial mean context: width (32)
        #   - Spatial max context: width (32)
        #   - Raw center pixel skip: in_channels (5)
        # Total head input = width * 3 + in_channels = 101 features
        head_in = width * 3 + in_channels
        self.fc_layers = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1)
        )
        self.model_name = 'fullres_dilated_film'

    def forward(self, x, met=None):
        """
        Args:
            x: Tensor of shape (B, in_channels, H, W) where H=W=S (odd integer >= 1).
            met: Tensor of shape (B, n_met) or None.
        Returns:
            Tensor of shape (B,) with predicted surface temperature anomaly (°C).
        """
        B, Ch, H, W = x.shape

        # Center pixel values (unpadded)
        centre_pixel = x[:, :, H // 2, W // 2]

        if self.pad_to_max and (H < self.max_size or W < self.max_size):
            pad_h = self.max_size - H
            pad_w = self.max_size - W
            x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
                      mode='constant', value=0.0)
            H, W = x.shape[2], x.shape[3]

        # Extract full-resolution features
        f = self.body(x)

        # Apply FiLM weather modulation if weather features provided
        if self.film is not None and met is not None and met.numel() > 0:
            film_out = self.film(met)
            gamma = 1.0 + torch.tanh(film_out[:, :self.width])
            beta = film_out[:, self.width:]
            f = f * gamma[:, :, None, None] + beta[:, :, None, None]

        # Spatial feature representations
        fc = f[:, :, H // 2, W // 2]      # Feature AT center pixel
        f_mean = f.mean(dim=(2, 3))        # Context average across tile
        f_max = f.amax(dim=(2, 3))         # Context maximum across tile

        head_input = torch.cat([fc, f_mean, f_max, centre_pixel], dim=1)
        out = self.fc_layers(head_input)
        return out.view(B)


def build_fullres_model(spatial_size=81, in_channels=5, n_met=8, width=32,
                        hidden=64, pad_to_max=False):
    """Factory helper creating FullResDilatedCNN with verified defaults."""
    return FullResDilatedCNN(
        in_channels=in_channels,
        n_met=n_met,
        width=width,
        rates=(1, 1, 2, 4, 8, 16),
        hidden=hidden,
        film_hidden=16,
        pad_to_max=pad_to_max
    )
