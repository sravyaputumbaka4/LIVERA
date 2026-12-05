
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[1]

FRAME_DIR = PROJECT / "data/processed/vision/frames5"
DATA_DIR = PROJECT / "data/processed/vision"
OUTPUT_DIR = PROJECT / "experiments/results/vision"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 16
POSITIONS = [10, 30, 50, 70, 90]

torch.set_num_threads(4)

print("Device:", DEVICE)

# ImageNet preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class FrameDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image = Image.open(
            record["frame_path"]
        ).convert("RGB")

        return transform(image), index


# Load official split datasets
records = []

for split in ["train", "val", "test"]:

    df = pd.read_csv(DATA_DIR / f"vision_{split}.csv")

    for _, row in df.iterrows():

        video_id = str(row["video_id"])

        for position in POSITIONS:

            frame_path = (
                FRAME_DIR / split / video_id /
                f"frame_{position:02d}.jpg"
            )

            if not frame_path.exists():
                raise FileNotFoundError(frame_path)

            records.append({
                "video_id": video_id,
                "split": split,
                "visual_label": int(row["visual_label"]),
                "frame_position": position,
                "frame_path": str(frame_path)
            })

print("Total frames:", len(records))

# Load pretrained MobileNetV3-Small
print("\nLoading pretrained MobileNetV3-Small...")

weights = MobileNet_V3_Small_Weights.DEFAULT

network = mobilenet_v3_small(weights=weights)

# Remove classification head and retain 576-dimensional embeddings
network.classifier = nn.Identity()

network = network.to(DEVICE)
network.eval()

print("Feature extractor ready.")

dataset = FrameDataset(records)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

all_embeddings = np.zeros(
    (len(records), 576),
    dtype=np.float32
)

print("\nExtracting embeddings...")

with torch.inference_mode():

    for batch_number, (images, indices) in enumerate(loader):

        images = images.to(DEVICE)

        embeddings = network(images)

        all_embeddings[indices.numpy()] = (
            embeddings.cpu().numpy()
        )

        processed = min(
            (batch_number + 1) * BATCH_SIZE,
            len(records)
        )

        if processed % 160 == 0 or processed == len(records):
            print(f"Processed {processed}/{len(records)} frames")

# Save individual frame embeddings
np.savez_compressed(
    OUTPUT_DIR / "mobilenetv3_frame_embeddings.npz",
    embeddings=all_embeddings
)

frame_manifest = pd.DataFrame(records)

frame_manifest.to_csv(
    OUTPUT_DIR / "mobilenetv3_frame_manifest.csv",
    index=False
)

# Aggregate five frame embeddings into one video embedding
embedding_lookup = {}

for index, record in enumerate(records):

    key = (record["split"], record["video_id"])

    embedding_lookup.setdefault(key, []).append(
        all_embeddings[index]
    )

video_records = []
video_embeddings = []

for (split, video_id), vectors in embedding_lookup.items():

    if len(vectors) != 5:
        raise ValueError(
            f"Expected 5 frames for {video_id}, got {len(vectors)}"
        )

    # Mean pooling across five frame embeddings
    aggregated = np.mean(
        np.stack(vectors),
        axis=0
    )

    video_embeddings.append(aggregated)

    video_records.append({
        "video_id": video_id,
        "split": split
    })

video_embeddings = np.stack(video_embeddings)

np.savez_compressed(
    OUTPUT_DIR / "mobilenetv3_video_embeddings.npz",
    embeddings=video_embeddings
)

pd.DataFrame(video_records).to_csv(
    OUTPUT_DIR / "mobilenetv3_video_manifest.csv",
    index=False
)

print("\nFEATURE EXTRACTION COMPLETE")
print("=" * 45)

print("Frame embeddings:", all_embeddings.shape)
print("Video embeddings:", video_embeddings.shape)

print("\nVideos by split:")
print(
    pd.DataFrame(video_records)["split"]
    .value_counts()
)

print("\nSaved:")
print("mobilenetv3_frame_embeddings.npz")
print("mobilenetv3_frame_manifest.csv")
print("mobilenetv3_video_embeddings.npz")
print("mobilenetv3_video_manifest.csv")
