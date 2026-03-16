import clip
import torch.nn as nn
# from open_clip import create_model_from_pretrained, create_model_and_transforms
from clip import load
import os
import csv
from tqdm import tqdm
from PIL import Image
import json
import torch


torch.manual_seed(66)             # CPU
torch.cuda.manual_seed(66)        # 当前GPU
torch.cuda.manual_seed_all(66)    # 所有GPU

def benchmark_model(base_model, model, benchmark_dir, device = "cpu"):

    _, preprocess = load(base_model, device=device)
    image_dir = os.path.join(benchmark_dir, 'MLLM_VLM Images')
    csv_file = os.path.join(benchmark_dir, 'Questions.csv')

    csv_outfile = open('Prediction_Results_OpenAICLIP', 'w', newline='')
    csv_writer = csv.writer(csv_outfile)
    csv_writer.writerow(['qid1', 'qid2', 'pred1', 'pred2', 'gt1', 'gt2', 'q1score', 'q2score'])  # header

    categories = [
        'Orientation and Direction', 'Presence of Specific Features', 
        'State and Condition', 'Quantity and Count', 
        'Positional and Relational Context', 'Color and Appearance',
        'Structural Characteristics', 'Texts',
        'Viewpoint and Perspective'
    ]

    pair_accuracies = {category: 0 for category in categories}
    num_pairs = 0
    
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for i, row in tqdm(enumerate(reader)):
            qid1, qtype1, statement1 = row
        
            # Get next row for the pair
            row = next(reader, None)
            if not row:
                break
            qid2, qtype2, statement2 = row
            
            qid1, qid2 = int(qid1), int(qid2)
            
            img1 = Image.open(os.path.join(image_dir, qtype1, f'{qid1}.jpg'))
            img2 = Image.open(os.path.join(image_dir, qtype1, f'{qid2}.jpg'))

            text1 = 'a photo of ' + statement1
            text2 = 'a photo of ' + statement2

            text1 = clip.tokenize([text1]).to(device)
            text2 = clip.tokenize([text2]).to(device)
            
            img1 = preprocess(img1).unsqueeze(0).to(device)
            img2 = preprocess(img2).unsqueeze(0).to(device)
            imgs = torch.cat((img1, img2), dim=0)

            with torch.no_grad():
                model.eval().float()
                logits_per_image1, logits_per_text1 = model(imgs, text1)
                logits_per_image2, logits_per_text2 = model(imgs, text2)
                
                probs1 = logits_per_text1.softmax(dim=-1).cpu().numpy()
                probs2 = logits_per_text2.softmax(dim=-1).cpu().numpy()

            img1_score1 = probs1[0][0]
            img1_score2 = probs2[0][0]
            
            pred1 = "img1" if img1_score1 > 0.5 else "img2"
            pred2 = "img1" if img1_score2 > 0.5 else "img2"

            gt1 = "img1" if qid1 % 2 == 1 else "img2"
            gt2 = "img1" if qid2 % 2 == 1 else "img2"

            csv_writer.writerow([qid1, qid2, pred1, pred2, gt1, gt2, img1_score1, img1_score2])
                
            current_category = categories[num_pairs // 15]
            if pred1 == gt1 and pred2 == gt2:
                pair_accuracies[current_category] += 1
            num_pairs += 1
            
        csv_outfile.close()

    # Calculate percentage accuracies
    Category_Score_List = []
    
    for category in pair_accuracies:
        pair_accuracies[category] = (pair_accuracies[category] / (num_pairs // len(categories))) * 100
        Category_Score_List.append(pair_accuracies[category])
        
    pair_accuracies['average_score'] = sum(Category_Score_List)/len(Category_Score_List)

    return pair_accuracies

base_model = "pretrained_weights/CLIP/ViT-L-14.pt"
data = "dataset/MMVP_VLM"

model, _ = clip.load("pretrained_weights/CLIP/ViT-L-14.pt", jit=False)
model = model.cuda()
clip_model_device = next(model.parameters()).device
results_clip = benchmark_model(base_model, model, data, clip_model_device)
print(results_clip)

state_dict = torch.load('/lpai/volumes/so-volume-bd-ga/lhp/models/BAAI_DIVA/OpenAICLIP/OpenAI-ViT-L-14-224.pth')
model.load_state_dict(state_dict)
model = model.cuda()
clip_model_device = next(model.parameters()).device
results_openai = {f'openai-ViT-L-14': benchmark_model(base_model, model, data, clip_model_device)}
# Merge results
results = {**results_openai}

# Convert results to format suitable for star plot
categories = results[list(results.keys())[0]].keys()
data = {'Categories': list(categories)}
for model in list(results_openai.keys()):
    data[model] = [results[model][category] for category in categories]

print(results)