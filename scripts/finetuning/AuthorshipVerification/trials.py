import warnings
warnings.filterwarnings('ignore') 

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.nn.functional import cosine_similarity

from argparse import ArgumentParser

PROJ_DIR = 'latin-morpheme-tokenization'

parser = ArgumentParser()
parser.add_argument("--model_idx", type=int, required=True)
parser.add_argument("--checkpoint", type=int, default=500690)
args = parser.parse_args()

model_idx = args.model_idx
checkpoint = args.checkpoint


tokenizers = [
    'ULM-tokenizer_train-latincy-sub-05-unsegmented_v-30000_sf-0.75',
    'ULM-tokenizer_train-latincy-sub-05-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
    'ULM-tokenizer_train-latincy-sub-05-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
    'MorphWeightedULM-tokenizer_train-latincy-sub-05-unsegmented_v-30000_w-0.5_lem_sf-0.75',

    'WordPiece-tokenizer_train-latincy-unsegmented_v-30000',
    'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
    'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
    'MorphInitWordPiece-tokenizer_train-latincy-unsegmented_v-30000_lem'
]
models = [
    # ulm models
    'base-bert_latincy-sub-05-unsegmented-tok-train_v-30000_sf-0.75_pretrain-latincy-unsegmented_ULM',
    'base-bert_latincy-sub-05-segmented-tok-train_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True_pretrain-latincy-segmented_ULM',
    'base-bert_latincy-sub-05-segmented-tok-train_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True_pretrain-latincy-segmented_ULM',
    'base-bert_latincy-sub-05-unsegmented-tok-train_v-30000_w-0.5_lem_sf-0.75_pretrain-latincy-unsegmented_MorphWeightedULM',
    
    # wordpiece models
    'base-bert_latincy-unsegmented-tok-train_v-30000_pretrain-latincy-unsegmented_WordPiece',
    'base-bert_latincy-segmented-tok-train_v-30000_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True_pretrain-latincy-segmented_WordPiece',
    'base-bert_latincy-segmented-tok-train_v-30000_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True_pretrain-latincy-segmented_WordPiece',
    'base-bert_latincy-unsegmented-tok-train_v-30000_lem_pretrain-latincy-unsegmented_MorphInitWordPiece',
]



# -------------------------------
# Load tokenizer and model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = models[model_idx] #"bowphs/LaBerta"  
#model_name = 'base-bert_latincy-unsegmented-tok-train_v-30000_pretrain-latincy-unsegmented_WordPiece_iter_2000000'
#model_name = 'small-bert_latincy-unsegmented-tok-train_v-30000_pretrain-latincy-unsegmented_WordPiece_iter_0500000'
#model_name = 'base-bert_latincy-sub-05-unsegmented-tok-train_v-30000_sf-0.75_pretrain-latincy-unsegmented_ULM_iter_1000000'
model_path = f"{PROJ_DIR}/hf_models/pretrained/{model_name}/checkpoint-{checkpoint}"
tokenizer_path = f"{PROJ_DIR}/tokenizers/{tokenizers[model_idx]}"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
model = AutoModel.from_pretrained(model_path).to(device).eval()

# -------------------------------
# Mean Pooling Embedding Function
# -------------------------------
def mean_pool(text):
    tokens = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        output = model(**tokens).last_hidden_state  # [batch, seq, hidden]
        mask = tokens.attention_mask.unsqueeze(-1).expand(output.size())
        masked_output = output * mask
        mean_emb = masked_output.sum(1) / mask.sum(1)
    return mean_emb.squeeze().cpu()

def cls_pool(text):
    tokens = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512).to(device)
    with torch.no_grad():
        output = model(**tokens).last_hidden_state  # [batch, seq, hidden]
    return output[:, 0, :].squeeze().cpu()  # CLS token

# -------------------------------
# Trial Simulation Function
# -------------------------------
def simulate_trials(df, n_trials=3):
    authors = df['target1'].unique()
    assert len(authors) == 22
    trials = []

    for seed in range(n_trials):
        np.random.seed(seed)
        trial_pairs = []

        for author in authors:
            pos = df[(df['target1'] == author) & (df['target2'] == author)]
            neg = df[((df['target1'] == author) & (df['target2'] != author)) |
                     ((df['target1'] != author) & (df['target2'] == author))]

            sampled_pos = pos.sample(n=5, random_state=seed)
            sampled_neg = neg.sample(n=5, random_state=seed)
            trial_pairs.append(sampled_pos)
            trial_pairs.append(sampled_neg)

        trial_df = pd.concat(trial_pairs).reset_index(drop=True)
        trials.append(trial_df)

    return trials

# -------------------------------
# Evaluation Loop
# -------------------------------
def evaluate_trial(trial_df):
    sims, golds = [], []
    pool_func = mean_pool #if model_name == 'bowphs/LaBerta' else cls_pool

    for _, row in tqdm(trial_df.iterrows(), total=len(trial_df)):
        emb1 = pool_func(row['text1'])
        emb2 = pool_func(row['text2'])
        sim = cosine_similarity(emb1, emb2, dim=0).item()
        label = int(row['target1'] == row['target2'])
        sims.append(sim)
        golds.append(label)

    # Threshold sweep
    thresholds = np.linspace(0.1, 0.9, 100)
    best_acc, best_f1, best_thresh = 0, 0, 0
    best_prec, best_rec = 0, 0

    for thresh in thresholds:
        preds = [1 if s >= thresh else 0 for s in sims]
        acc = accuracy_score(golds, preds)
        f1 = f1_score(golds, preds, average='weighted')
        prec = precision_score(golds, preds, average='weighted')
        rec = recall_score(golds, preds, average='weighted')
        if f1 > best_f1:
            best_f1 = f1
            best_acc = acc
            best_thresh = thresh
            best_prec = prec
            best_rec = rec

    return best_acc, best_f1, best_thresh, best_prec, best_rec


def create_disjoint_folds(df, seed=42):
    np.random.seed(seed)
    authors = df['target1'].unique()
    assert len(authors) == 22

    pos_pool = df[df['target1'] == df['target2']]
    neg_pool = df[df['target1'] != df['target2']]
    
    fold1, fold2, fold3 = [], [], []
    
    for author in authors:
        pos = pos_pool[(pos_pool['target1'] == author) & (pos_pool['target2'] == author)]
        neg = neg_pool[((neg_pool['target1'] == author) & (neg_pool['target2'] != author)) |
                       ((neg_pool['target1'] != author) & (neg_pool['target2'] == author))]
        
        # Shuffle to ensure random selection
        pos = pos.sample(frac=1, random_state=seed).reset_index(drop=True)
        neg = neg.sample(frac=1, random_state=seed).reset_index(drop=True)

        # Select 15 pos and 15 neg per author, and split into 3 disjoint parts
        for i, fold in enumerate([fold1, fold2, fold3]):
            fold.append(pos.iloc[i*5:(i+1)*5])
            fold.append(neg.iloc[i*5:(i+1)*5])

    fold1_df = pd.concat(fold1).reset_index(drop=True)
    fold2_df = pd.concat(fold2).reset_index(drop=True)
    fold3_df = pd.concat(fold3).reset_index(drop=True)
    
    return [fold1_df, fold2_df, fold3_df]

def evaluate_fold(test_df, sim_lookup, threshold):
    preds, golds = [], []
    for idx, row in test_df.iterrows():
        sim = sim_lookup[(row['text1_id'], row['text2_id'])]
        pred = 1 if sim >= threshold else 0
        gold = int(row['target1'] == row['target2'])
        preds.append(pred)
        golds.append(gold)
    return (accuracy_score(golds, preds), 
            f1_score(golds, preds, average='weighted'),
            precision_score(golds, preds, average='weighted'),
            recall_score(golds, preds, average='weighted'))

def run_crossval(df):
    folds = create_disjoint_folds(df)
    results = []

    # Precompute all embeddings to avoid recomputation
    all_texts = pd.concat(folds)[['text1_id', 'text1', 'text2_id', 'text2']].drop_duplicates()
    emb_cache = {}
    for _, row in tqdm(all_texts.iterrows(), total=len(all_texts)):
        if row['text1_id'] not in emb_cache:
            emb_cache[row['text1_id']] = mean_pool(row['text1'])
        if row['text2_id'] not in emb_cache:
            emb_cache[row['text2_id']] = mean_pool(row['text2'])

    # Precompute all similarities
    sim_cache = {}
    for fold in folds:
        for _, row in fold.iterrows():
            k = (row['text1_id'], row['text2_id'])
            if k not in sim_cache:
                sim = cosine_similarity(
                    emb_cache[row['text1_id']], emb_cache[row['text2_id']], dim=0
                ).item()
                sim_cache[k] = sim

    for i in range(3):
        val_folds = [folds[j] for j in range(3) if j != i]
        val_df = pd.concat(val_folds).reset_index(drop=True)
        test_df = folds[i]

        # Tune threshold on val set
        thresholds = np.linspace(0.1, 0.9, 100)
        best_f1 = -1
        best_thresh = 0.5
        for t in thresholds:
            acc, f1, prec, rec = evaluate_fold(val_df, sim_cache, t)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t

        # Evaluate on test set using best threshold
        test_acc, test_f1, test_prec, test_rec = evaluate_fold(test_df, sim_cache, best_thresh)
        print(f"Fold {i+1} | Test Acc: {test_acc:.3f} | Test F1: {test_f1:.3f} | Thresh: {best_thresh:.2f} | Test Prec: {test_prec:.3f} | Test Rec: {test_rec:.3f}")
        results.append((test_acc, test_f1, test_prec, test_rec))

    accs, f1s, precs, recs = zip(*results)
    print(f"\nFinal Avg Acc: {np.mean(accs):.3f}")
    print(f"Final Avg F1: {np.mean(f1s):.3f}")
    print(f"Final Avg Prec: {np.mean(precs):.3f}")
    print(f"Final Avg Rec: {np.mean(recs):.3f}")
    results_dict = {
        "accs": accs,
        "f1s": f1s,
        "precs": precs,
        "recs": recs,
        "avg_acc": np.mean(accs),
        "avg_f1": np.mean(f1s),
        "avg_prec": np.mean(precs),
        "avg_rec": np.mean(recs)
    }
    return results_dict


# -------------------------------
# Main Function
# -------------------------------
def run_all(df):
    trials = simulate_trials(df)
    results = []

    for i, trial_df in enumerate(trials):
        print(f"\nRunning Trial {i+1}")
        acc, f1, thresh, prec, rec = evaluate_trial(trial_df)
        print(f"Trial {i+1} -- Accuracy: {acc:.3f}, F1: {f1:.3f}, Best Threshold: {thresh:.2f}, Precision: {prec:.3f}, Recall: {rec:.3f}")
        results.append((acc, f1, thresh, prec, rec))

    accs, f1s, threshs, precs, recs = zip(*results)
    print(f"\nAverage Accuracy: {np.mean(accs):.3f}")
    print(f"Average Weighted F1: {np.mean(f1s):.3f}")
    print(f"Average Precision: {np.mean(precs):.3f}")
    print(f"Average Recall: {np.mean(recs):.3f}")
    results_dict = {
        "accs": accs,
        "precs": precs,
        "recs": recs,
        "f1s": f1s,
        "threshs": threshs,
        "avg_acc": np.mean(accs),
        "avg_prec": np.mean(precs),
        "avg_rec": np.mean(recs),
        "avg_f1": np.mean(f1s)
    }
    return results_dict

def check_embedding_norms(model, tokenizer, texts):
    for text in texts:
        emb = mean_pool(text)
        print(f"{text[:30]}... → norm = {torch.norm(emb):.3f}")

# -------------------------------
# Load data and run
# -------------------------------
df = pd.read_csv("data/authorship_verification_dataset.tsv", sep="\t")  # must include: text1, text2, target1, target2



results = run_crossval(df)

# dump results to tsv
results_df = pd.DataFrame(results)
model_name = model_name.replace("/", "_")
save_path = f"{PROJ_DIR}/results/authorship_verification/{model_name}_checkpoint-{checkpoint}_results.tsv"
with open(save_path, "w") as f:
    for key, value in results.items():
        f.write(f"{key}\t{value}\n")

