"""
PyTorch VGG-16 Deep Convolutional Feature Extraction Module
Author: Matheus Paixão
Domain: Computer Vision & Deep Representation Learning

Extracts 4096-dimensional high-level bottleneck representation vectors
from raw images using pre-trained VGG-16 backbone architectures.
"""

import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from typing import List


class VGG16FeatureExtractor:
    """Pre-trained VGG-16 feature extraction pipeline."""

    def __init__(self, device: str = None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained VGG-16 model
        vgg16 = models.vgg16(pretrained=True)
        # Strip final classification layer to get 4096-dim FC7 bottleneck features
        self.features_extractor = torch.nn.Sequential(*list(vgg16.classifier.children())[:-1])
        self.backbone = vgg16.features
        self.avgpool = vgg16.avgpool
        
        self.model = vgg16
        self.model.eval()
        self.model.to(self.device)

        # Standard ImageNet pre-processing transform pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_image_features(self, img_path: str) -> np.ndarray:
        """Extracts 4096-dim feature vector for a single image file."""
        image = Image.open(img_path).convert('RGB')
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            x = self.backbone(tensor)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            features = self.features_extractor(x)
            
        return features.cpu().numpy().squeeze()

    def process_dataset(self, image_folder: str, output_csv_path: str) -> pd.DataFrame:
        """Extracts features for all images in folder and exports to CSV."""
        image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        feature_list = []
        
        print(f"[+] Processing {len(image_files)} images from {image_folder}...")
        for i, filename in enumerate(image_files):
            img_path = os.path.join(image_folder, filename)
            try:
                vec = self.extract_image_features(img_path)
                row_dict = {'filename': filename}
                for dim_idx, val in enumerate(vec):
                    row_dict[f'f_{dim_idx}'] = val
                feature_list.append(row_dict)
            except Exception as e:
                print(f"[-] Error processing {filename}: {e}")
                
        df = pd.DataFrame(feature_list)
        df.to_csv(output_csv_path, index=False)
        print(f"[+] Successfully saved extracted feature matrix: {output_csv_path} (Shape: {df.shape})")
        return df


if __name__ == "__main__":
    extractor = VGG16FeatureExtractor()
    print("[+] VGG-16 Feature Extraction engine initialized ready for processing.")
