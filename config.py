import torch
import os

class TestConfig:
    def __init__(self):
        self.orig_dir = r'E:\0613\train_liutai\for 1DRSAIS\I'
        self.low_freq_dir = r'E:\0613\train_liutai\for 1DRSAIS\1'
        self.high1_freq_dir = r'E:\0613\train_liutai\for 1DRSAIS\2'
        self.high2_freq_dir = r'E:\0613\train_liutai\for 1DRSAIS\3'
        self.high3_freq_dir = r'E:\0613\train_liutai\for 1DRSAIS\4'
        self.output_dir = r'E:\0613\train_liutai\for 1DRSAIS\5'
        os.makedirs(self.output_dir, exist_ok=True)
        self.model_path = r'E:\0613\train_liutai\for 1DRSAIS\best_model.pth'
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")