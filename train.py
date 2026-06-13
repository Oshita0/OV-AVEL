import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score
import os

from dataloader import AutoPairedDataset
from model import Tunable_OV_AVEL


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * bce_loss).mean()


def load_seen_classes(root_dir):
    # This automatically reads your 'seen' list from the CSV
    seen_classes = set()
    csv_path = os.path.join(root_dir, "meta_anno_files", "ovave_train_close_categories.csv")
    try:
        with open(csv_path, 'r') as f:
            for line in f:
                cat = line.strip().split(',')[0]  # Grab the first column
                if cat and cat != "category":  # Ignore header
                    seen_classes.add(cat)
    except Exception as e:
        print(f"⚠️ Warning: Could not read seen categories list. ({e})")
    return seen_classes


def evaluate_paper_metrics(model, dataloader, device, seen_classes):
    model.eval()

    # 1. Load the ENTIRE text dictionary to test true Open-Vocabulary!
    all_texts_dict = torch.load("real_text_embeddings.pt", weights_only=True)
    category_names = list(all_texts_dict.keys())
    # Shape: [Num_Categories, 1024]
    all_text_tensors = torch.stack(list(all_texts_dict.values())).to(device)

    stats = {
        'seen': {'vids': 0, 'acc_c': 0, 'eve_c': 0, 'eve_t': 0, 'seg_p': [], 'seg_l': []},
        'unseen': {'vids': 0, 'acc_c': 0, 'eve_c': 0, 'eve_t': 0, 'seg_p': [], 'seg_l': []},
        'total': {'vids': 0, 'acc_c': 0, 'eve_c': 0, 'eve_t': 0, 'seg_p': [], 'seg_l': []}
    }

    with torch.no_grad():
        for a_feat, v_feat, _, labels, categories in dataloader:
            a_feat, v_feat, labels = a_feat.to(device), v_feat.to(device), labels.to(device)
            fused_timeline = model(a_feat, v_feat)

            # THE FIX: L2 Normalize the model output and the text dictionary vectors
            fused_timeline = F.normalize(fused_timeline, p=2, dim=-1)
            all_text_tensors = F.normalize(all_text_tensors, p=2, dim=-1)

            # Matrix multiply and apply the exact same temperature scale!
            logits = torch.matmul(fused_timeline, all_text_tensors.T) * 20.0
            probs = torch.sigmoid(logits)

            for b in range(probs.size(0)):
                true_cat = categories[b]
                true_cat_idx = category_names.index(true_cat)
                label_vid = labels[b].cpu().numpy()

                # 3. What category does the model actually think this is?
                # Find the category with the highest peak probability in this video
                video_max_probs = probs[b].max(dim=0)[0]
                pred_cat_idx = torch.argmax(video_max_probs).item()

                # 4. Extract the timeline for the predicted category
                pred_vid = (probs[b, :, pred_cat_idx] > 0.5).cpu().numpy()

                # 5. THE PUNISHMENT: If it guessed "chainsaw" but it's a "dog", it fails the video entirely.
                if pred_cat_idx != true_cat_idx:
                    pred_vid = np.zeros(10)

                groups = ['total']
                if true_cat in seen_classes:
                    groups.append('seen')
                else:
                    groups.append('unseen')

                acc_hit = (pred_vid.sum() > 0) == (label_vid.sum() > 0)
                intersection = np.logical_and(pred_vid, label_vid).sum()
                union = np.logical_or(pred_vid, label_vid).sum()
                eve_hit = (union > 0) and (intersection / union >= 0.5)
                has_event = union > 0

                for g in groups:
                    stats[g]['vids'] += 1
                    if acc_hit:
                        stats[g]['acc_c'] += 1
                    stats[g]['seg_p'].extend(pred_vid)
                    stats[g]['seg_l'].extend(label_vid)
                    if has_event:
                        stats[g]['eve_t'] += 1
                        if eve_hit:
                            stats[g]['eve_c'] += 1

    results = {}
    for g in ['seen', 'unseen', 'total']:
        s = stats[g]
        acc = (s['acc_c'] / s['vids']) * 100 if s['vids'] > 0 else 0.0
        seg = accuracy_score(s['seg_l'], s['seg_p']) * 100 if s['seg_l'] else 0.0
        eve = (s['eve_c'] / s['eve_t']) * 100 if s['eve_t'] > 0 else 0.0
        avg = (acc + seg + eve) / 3.0
        results[g] = (acc, seg, eve, avg)

    return results


def run_experiment(config_name, hidden_expansion, gamma, epochs=10):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load the seen classes list
    seen_classes = load_seen_classes("./")
    print(f"📦 Loaded {len(seen_classes)} 'Seen' categories for the split.")

    dataset = AutoPairedDataset("./")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    model = Tunable_OV_AVEL(hidden_expansion=hidden_expansion).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = FocalLoss(gamma=gamma)

    print(f"\n🚀 Training: {config_name}")
    print("-" * 115)
    print(f"| {'Method':<10} | {'SEEN (Acc / Seg / Eve / Avg)':<28} | {'UNSEEN (Acc / Seg / Eve / Avg)':<28} | {'TOTAL (Acc / Seg / Eve / Avg)':<28} |")
    print("-" * 115)

    for epoch in range(epochs):
        model.train()
        for a_feat, v_feat, text_feat, labels, _ in dataloader:
            a_feat, v_feat, text_feat, labels = a_feat.to(device), v_feat.to(device), text_feat.to(device), labels.to(device)

            optimizer.zero_grad()
            fused_timeline = model(a_feat, v_feat)

            # Ensure everything is normalized identically to the evaluation loop
            fused_timeline = F.normalize(fused_timeline, p=2, dim=-1)
            text_feat = F.normalize(text_feat, p=2, dim=-1)

            # --- LOSS 1: Temporal Localization Loss (Focal) ---
            # Does the event happen at the right time?
            logits = torch.sum(fused_timeline * text_feat.unsqueeze(1), dim=-1) * 20.0
            loc_loss = criterion(logits, labels)

            # --- LOSS 2: THE FIX - In-Batch Contrastive Classification Loss ---
            # Does the model actually know what category this is?
            # 1. Pool the timeline into a single vector per video
            vid_pooled = fused_timeline.mean(dim=1)
            vid_pooled = F.normalize(vid_pooled, p=2, dim=-1)

            # 2. Compare every video in the batch against EVERY text prompt in the batch
            sim_matrix = torch.matmul(vid_pooled, text_feat.T) * 20.0

            # 3. The correct match is the diagonal (0 matches 0, 1 matches 1)
            targets = torch.arange(a_feat.size(0)).to(device)

            # standard CrossEntropy forces the model to push away from wrong categories
            class_loss = F.cross_entropy(sim_matrix, targets)

            # --- Combine and Optimize ---
            # Give the classification loss a slight boost to fix the 26% Acc
            total_loss = loc_loss + (1.5 * class_loss)

            total_loss.backward()
            optimizer.step()

        res = evaluate_paper_metrics(model, dataloader, device, seen_classes)

        # Format the massive matrix line
        m_str = f"Epoch {epoch+1}"
        s_str = f"{res['seen'][0]:>4.1f}  {res['seen'][1]:>4.1f}  {res['seen'][2]:>4.1f}  {res['seen'][3]:>4.1f}"
        u_str = f"{res['unseen'][0]:>4.1f}  {res['unseen'][1]:>4.1f}  {res['unseen'][2]:>4.1f}  {res['unseen'][3]:>4.1f}"
        t_str = f"{res['total'][0]:>4.1f}  {res['total'][1]:>4.1f}  {res['total'][2]:>4.1f}  {res['total'][3]:>4.1f}"

        print(f"| {m_str:<10} | {s_str:>28} | {u_str:>28} | {t_str:>28} |")

    torch.save(model.state_dict(), f"weights_{config_name}.pth")
    print("-" * 115)
    print("✅ Finished.")


if __name__ == "__main__":
    run_experiment("V2_SwiGLU_WideBrain", hidden_expansion=8, gamma=2.0, epochs=12)
