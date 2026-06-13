# 5_extract_text.py
import torch
import os
from imagebind import data
from imagebind.models import imagebind_model

print("🚀 Loading ImageBind to process Text Categories...")
device = "cpu"  # We can do this on the CPU, text is very lightweight!
model = imagebind_model.imagebind_huge(pretrained=False)
model.load_state_dict(torch.load(".checkpoints/imagebind_huge.pth", weights_only=True))
model.eval()

# Get the category names from your folder structure
video_root = "./extracted_features/ovave_dataset_preprocessed/test/video"
categories = os.listdir(video_root)

print(f"Found {len(categories)} categories. Embedding text...")
text_dict = {}

with torch.no_grad():
    for cat in categories:
        # Clean up the folder name (e.g., "dog_barking" -> "A dog barking")
        clean_text = f"A photo and audio of {cat.replace('_', ' ')}"
        inputs = {
            imagebind_model.ModalityType.TEXT: data.load_and_transform_text([clean_text], device)
        }
        embeddings = model(inputs)
        text_dict[cat] = embeddings[imagebind_model.ModalityType.TEXT].cpu().squeeze()

torch.save(text_dict, "real_text_embeddings.pt")
print("✅ Saved to real_text_embeddings.pt!")
