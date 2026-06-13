import os
import torch
import json
from torch.utils.data import Dataset


class AutoPairedDataset(Dataset):
    def __init__(self, root_dir):
        print("🔍 Auto-discovering dataset structure...")
        self.samples = []

        # 1. Load the REAL JSON Annotations
        # Based on your screenshot, we use 'released_ovavel_dataset_anno.json'
        json_path = os.path.join(root_dir, "meta_anno_files", "released_ovavel_dataset_anno.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"❌ Cannot find JSON at {json_path}")

        with open(json_path, 'r') as f:
            self.annotations = json.load(f)
        print("✅ Loaded Ground Truth JSON.")

        # 2. Navigate to features
        video_root = os.path.join(root_dir, "extracted_features", "ovave_dataset_preprocessed", "test", "video")
        audio_root = os.path.join(root_dir, "extracted_features", "ovave_dataset_preprocessed", "test", "audio")

        categories = os.listdir(video_root)

        # Load the REAL text embeddings!
        text_path = os.path.join(root_dir, "real_text_embeddings.pt")
        self.text_embeddings = torch.load(text_path, weights_only=True)

        for category in categories:
            cat_vid_path = os.path.join(video_root, category)
            if not os.path.isdir(cat_vid_path):
                continue

            vid_ids = os.listdir(cat_vid_path)
            for vid_id in vid_ids:
                vid_folder = os.path.join(cat_vid_path, vid_id)
                aud_folder = os.path.join(audio_root, category, vid_id)

                # Check if this video exists in our JSON answer key!
                if os.path.isdir(vid_folder) and vid_id in self.annotations:
                    self.samples.append({
                        "vid_id": vid_id,
                        "prompt": category,
                        "vid_folder": vid_folder,
                        "aud_folder": aud_folder
                    })

        print(f"✅ Successfully paired {len(self.samples)} videos with JSON Ground Truth!")

    def _parse_labels(self, vid_id):
        anno = self.annotations[vid_id]

        # Grab the string representation of the array (e.g., "[0, 1, 1...]")
        label_str = anno['label']

        # Use Python's built-in JSON tool to convert the string back into a real list
        label_list = json.loads(label_str)

        # Convert it to a PyTorch tensor for the GPU
        return torch.tensor(label_list, dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. Video Tensors
        v_feats = []
        for i in range(1, 11):
            f_name = f"{i:08d}.pt"
            v_path = os.path.join(sample["vid_folder"], f_name)
            if os.path.exists(v_path):
                v_feats.append(torch.load(v_path, weights_only=True)['vision'].squeeze())
            else:
                v_feats.append(torch.zeros(1024))
        v_tensor = torch.stack(v_feats)

        # 2. Audio Tensors (THE REAL ONES)
        aud_folder = sample["aud_folder"]
        a_tensor = torch.zeros(10, 1024)  # Fallback

        if os.path.exists(aud_folder):
            aud_files = [f for f in os.listdir(aud_folder) if f.endswith('.pt')]
            if aud_files:
                aud_path = os.path.join(aud_folder, aud_files[0])
                # Load the real ImageBind audio tensor
                a_data = torch.load(aud_path, weights_only=True).get('audio')

                if a_data is not None:
                    a_data = a_data.squeeze()
                    # If it's a single audio feature [1024], stretch it across the 10-second timeline
                    if a_data.dim() == 1:
                        a_tensor = a_data.unsqueeze(0).expand(10, -1)
                    # If it's already temporal [T, 1024], just take the 10 seconds
                    else:
                        t = min(a_data.size(0), 10)
                        a_tensor[:t] = a_data[:t]

        # 3. THE REAL LABELS
        labels = self._parse_labels(sample["vid_id"])
        text_feat = self.text_embeddings[sample["prompt"]]

        return a_tensor, v_tensor, text_feat, labels, sample["prompt"]
