import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import json

CLASS_NAMES = ["forest", "water", "rocky", "soil"]

class DroneDataset(Dataset):
    def __init__(self, metadata_path, frame_dir, num_frames=32, video_list=None, is_train=False):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata_list = json.load(f)

        if video_list is not None:
            metadata_list = [m for m in metadata_list if m["filename"] in video_list]

        self.metadata = metadata_list
        self.frame_dir = frame_dir
        self.num_frames = num_frames
        self.class_names = CLASS_NAMES

        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(30),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.ToTensor(),
                AddGaussianNoise(std=0.02, p=0.5),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        video_name = os.path.splitext(item["filename"])[0]

        label_dict = item.get("labels", {})
        label = torch.tensor([float(label_dict.get(c, 0.0)) for c in self.class_names], dtype=torch.float32)

        frame_folder = os.path.join(self.frame_dir, video_name)
        if not os.path.isdir(frame_folder):
            raise FileNotFoundError(f"Frame folder not found: {frame_folder}")

        frame_files = sorted(os.listdir(frame_folder))[:self.num_frames]
        if len(frame_files) == 0:
            raise FileNotFoundError(f"No frames found in: {frame_folder}")

        frames = []
        for f in frame_files:
            img_path = os.path.join(frame_folder, f)
            img = Image.open(img_path).convert("RGB")
            frames.append(self.transform(img))

        while len(frames) < self.num_frames:
            frames.append(frames[-1].clone())

        frames = torch.stack(frames)
        return frames, label


class AddGaussianNoise:
    def __init__(self, std=0.02, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        noise = torch.randn_like(x) * self.std
        x = x + noise
        return torch.clamp(x, 0.0, 1.0)



"""
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import json

class DroneDataset(Dataset):
    def __init__(self, metadata_path, frame_dir, num_frames=32, video_list=None, is_train=False):
       
        with open(metadata_path, "r") as f:
            metadata_list = json.load(f)

        if video_list is not None:
            metadata_list = [m for m in metadata_list if m["filename"] in video_list]

        self.metadata = metadata_list
        self.frame_dir = frame_dir
        self.num_frames = num_frames
        if is_train:
            self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1
            ),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.02, p=0.5),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
                
        else:
            self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        video_name = os.path.splitext(item["filename"])[0]
        label_dict = item["labels"]
        label = torch.tensor(list(label_dict.values()), dtype=torch.float32)

        frame_folder = os.path.join(self.frame_dir, video_name)
        frame_files = sorted(os.listdir(frame_folder))[:self.num_frames]

        frames = []
        for f in frame_files:
            img_path = os.path.join(frame_folder, f)
            img = Image.open(img_path).convert("RGB")
            frames.append(self.transform(img))

        frames = torch.stack(frames)
        return frames, label
    
# adding noise
class AddGaussianNoise:
    def __init__(self, std=0.02, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x
        noise = torch.randn_like(x) * self.std
        x = x + noise
        return torch.clamp(x, 0.0, 1.0)
"""