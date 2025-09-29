import torch
import os
import argparse
from config import TestConfig
from network import EnhancedReconstructionNet
from dataset import TestDataset
from PIL import Image
import numpy as np

def run_test(config):
    dataset = TestDataset(config)
    model = EnhancedReconstructionNet().to(config.device)
    if os.path.exists(config.model_path):
        model.load_state_dict(torch.load(config.model_path, map_location=config.device))
        print(f"Successfully loaded model: {config.model_path}")
    else:
        print(f"Error: Model file not found - {config.model_path}")
        return
    model.eval()
    os.makedirs(config.output_dir, exist_ok=True)
    print(f"\nProcessing {len(dataset)} images...")
    for i in range(len(dataset)):
        data = dataset[i]
        file_name = data['file_name']
        print(f"\nProcessing image {i+1}/{len(dataset)}: {file_name}")
        low_tensor = data['low'].unsqueeze(0).to(config.device)
        high1_tensor = data['high1'].unsqueeze(0).to(config.device)
        high2_tensor = data['high2'].unsqueeze(0).to(config.device)
        high3_tensor = data['high3'].unsqueeze(0).to(config.device)
        with torch.no_grad():
            output = model(low_tensor, high1_tensor, high2_tensor, high3_tensor)
        output_img = output.squeeze().cpu().numpy()
        output_img = (output_img * 255).astype(np.uint8)
        result_path = os.path.join(config.output_dir, f"{file_name}.jpg")
        Image.fromarray(output_img).save(result_path)
        print(f"Saved result: {result_path}")
    print("\nTest completed! All results have been saved to:", config.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Image fusion test program')
    parser.add_argument('--model', type=str, default='', help='Model file path')
    parser.add_argument('--output', type=str, default='', help='Output directory path')
    args = parser.parse_args()
    config = TestConfig()
    if args.model:
        config.model_path = args.model
    if args.output:
        config.output_dir = args.output
    run_test(config)