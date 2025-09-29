import os
from PIL import Image
from torchvision import transforms

class TestDataset:
    def __init__(self, config):
        self.config = config
        self.low_files = sorted([
            f for f in os.listdir(config.low_freq_dir)
            if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))
        ])
        self.file_paths = []
        for low_file in self.low_files:
            base_name = low_file.rsplit('_', 1)[0]
            ext = os.path.splitext(low_file)[1]
            paths = {
                'low': os.path.join(config.low_freq_dir, low_file),
                'high1': os.path.join(config.high1_freq_dir, f"{base_name}_2{ext}"),
                'high2': os.path.join(config.high2_freq_dir, f"{base_name}_3{ext}"),
                'high3': os.path.join(config.high3_freq_dir, f"{base_name}_4{ext}"),
                'orig': os.path.join(config.orig_dir, f"{base_name}{ext}"),
            }
            self.file_paths.append(paths)
    
    def __len__(self):
        return len(self.low_files)
    
    def __getitem__(self, idx):
        paths = self.file_paths[idx]
        low_img = Image.open(paths['low']).convert('L')
        high1_img = Image.open(paths['high1']).convert('L')
        high2_img = Image.open(paths['high2']).convert('L')
        high3_img = Image.open(paths['high3']).convert('L')
        orig_img = None
        if os.path.exists(paths['orig']):
            orig_img = Image.open(paths['orig']).convert('L')
        transform = transforms.ToTensor()
        result = {
            'low': transform(low_img),
            'high1': transform(high1_img),
            'high2': transform(high2_img),
            'high3': transform(high3_img),
            'file_name': os.path.basename(paths['low']).rsplit('_', 1)[0]
        }
        if orig_img:
            result['orig'] = transform(orig_img)
        return result