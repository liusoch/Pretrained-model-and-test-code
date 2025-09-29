import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedReconstructionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.low_adjust = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(1, 2, kernel_size=1),
            nn.Tanh()
        )
        self.high1_branch = self._make_high_branch(in_channels=1, out_channels=1)
        self.high2_branch = self._make_high_branch(in_channels=1, out_channels=1)
        self.high3_branch = self._make_high_branch(in_channels=1, out_channels=1)
        self.reconstruction = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def _make_high_branch(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )
    
    def forward(self, low, high1, high2, high3):
        params = self.low_adjust(low)
        scale = params[:, 0:1] * 0.3 + 1.0
        bias = params[:, 1:2] * 0.1
        adjusted_low = low * scale + bias
        high1_res = self.high1_branch(high1) * 0.5
        high2_res = self.high2_branch(high2) * 0.5
        high3_res = self.high3_branch(high3) * 0.5
        combined = torch.cat([adjusted_low, high1_res, high2_res, high3_res], dim=1)
        output = self.reconstruction(combined)
        return output