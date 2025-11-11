# adapted from https://github.com/Heidelberg-NLP/ancient-language-models/tree/main

import sys
import logging
import warnings
import glob
import argparse
#import evaluate
from functools import partial
from datasets import (
    ClassLabel,
    Dataset,
    DatasetDict,
    Value,
    Features,
    Sequence,
)
import numpy as np
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerBase,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    AutoConfig,
    #DataCollatorForTokenClassification,
    EarlyStoppingCallback,
)
from transformers.data.data_collator import DataCollatorMixin
from transformers.utils import PaddingStrategy

import wandb
import pandas as pd
from datetime import datetime
from conllu import parse
from models import BertForMultiHeadTokenClassification, MultiHeadTrainer, collapse_labels
import torch
from typing import Any, List, Dict, Union, Optional
from dataclasses import dataclass
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


BASE_PATH = '/work/pi_brenocon_umass_edu/marisa/latin-bert-morph'
DEBUG = False

@dataclass
class DataCollatorForMultiHeadTokenClassification(DataCollatorMixin):
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"
    tagset: Optional[Dict] = None
    predict_on: str = "first_tok" # options: first_tok, last_tok, mean_pool

    def torch_call(self, features):
        #print("\n=== DataCollator Call ===")
        #print("Collator: features[0].keys():", features[0].keys())

        # First handle the standard tokenizer features
        batch = self.tokenizer.pad(
            {k: [f[k] for f in features]  for k in ["input_ids", "attention_mask", "token_type_ids"] 
                      if k in features[0]},
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        sequence_length = batch["input_ids"].shape[1]
        padding_side = self.tokenizer.padding_side

        # --- Handle labels ---
        if any(f in features[0] for f in self.tagset.keys()):
            labels = []
            for feature in self.tagset.keys():
                feature_labels = []
                for f in features:
                    #label = f["labels"][feature]
                    label = f[feature]

                    # pad to sequence length
                    if len(label) > sequence_length:
                        # should not happen, but safe guard
                        label = label[:sequence_length]

                    if padding_side == "right":
                        padded = label + [self.label_pad_token_id] * (sequence_length - len(label))
                    else:
                        padded = [self.label_pad_token_id] * (sequence_length - len(label)) + label

                    feature_labels.append(padded)

                labels.append(torch.tensor(feature_labels, dtype=torch.long))

            if not isinstance(batch, dict):
                batch = dict(batch)
            
            batch["labels"] = labels

        # --- Handle word_ids (for mean_pool mode only) ---
        if self.predict_on == "mean_pool":
            max_len = batch["input_ids"].shape[1]
            word_ids = []
            for f in features:
                ids = f["word_ids"]
                ids = [wid if wid is not None else -1 for wid in ids]

                if len(ids) > max_len:
                    ids = ids[:max_len]

                padded = ids + [-1] * (max_len - len(ids))
                word_ids.append(padded)

            batch["word_ids"] = torch.tensor(word_ids, dtype=torch.long)

        return batch
        '''
        # Now handle the labels
        if "labels" in features[0]:
            sequence_length = batch["input_ids"].shape[1]
            padding_side = self.tokenizer.padding_side
            
            #print("Processing labels for sequence length:", sequence_length)
            
            labels = []
            for feature in self.tagset.keys():
                feature_labels = []
                for f in features:
                    label = f["labels"][feature]
                    if padding_side == "right":
                        padded = label + [self.label_pad_token_id] * (sequence_length - len(label))
                    else:
                        padded = [self.label_pad_token_id] * (sequence_length - len(label)) + label
                    feature_labels.append(padded)
                labels.append(torch.tensor(feature_labels, dtype=torch.long))
            
            # Convert batch to dict if it's not already
            if not isinstance(batch, dict):
                batch = dict(batch)
            
            # Add labels to the batch
            batch["labels"] = labels

        # also handle the word ids for mean_pool
        if self.predict_on == "mean_pool":
            #print("collator features[0].keys():", features[0].keys())
            # first word_ids 
            #print("collator features[0]['word_ids']: ", features[0]['word_ids'])
            max_len = batch["input_ids"].shape[1]
            word_ids = []
            for f in features:
                ids = f["word_ids"]
                # replace None with -1
                ids = [wid if wid is not None else -1 for wid in ids]
                # pad word_ids to same length as input_ids
                padded = ids + [-1] * (max_len - len(ids))
                word_ids.append(padded)
            batch["word_ids"] = torch.tensor(word_ids, dtype=torch.long)
        
        #print("Final batch type:", type(batch))
        #print("Final batch keys:", batch.keys())
        #print("=== End DataCollator Call ===\n")
        
        return batch
        '''
    
def prepare_data(file_paths: list, sentence_processor):
    """
    Reads a conllu file and returns the content sentences as well as their labels.
    """
    sentences, labels = [], []
    for file_path in file_paths:
        with open(file_path, "r", encoding="utf-8") as file:
            data = file.read()

        for sentence in parse(data):
            sent_tokens, sent_labels = sentence_processor(sentence)
            sentences.append(sent_tokens)
            labels.append(sent_labels)

    # labels is [ [{feat:val, feat:val, ...}, for each word] , for each sent]
    # new_labels is {feat: [ [val, for each word] , for each sent], feat: [...], ...}
    new_labels = {feat: [] for feat in labels[0][0].keys()}
    
    
    for feat in labels[0][0].keys():
        for sent_idx in range(len(labels)):   
            this_sent = []
            for word_idx in range(len(labels[sent_idx])):
                this_sent.append(labels[sent_idx][word_idx][feat])
            new_labels[feat].append(this_sent)

    return sentences, new_labels

'''
def tokenize_and_align_labels(examples, tokenizer, tagset, predict_on):
    """
    Tokenizes input text and aligns the labels with the tokenized output.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"], truncation=True, is_split_into_words=True, max_length=512
    )

    # Debug: Print example of tokenization for first sentence
    #print("\n=== Tokenization Debug ===")
    #print(f"Original tokens (first sentence): {examples['tokens'][0]}")
    #print(f"Tokenized (first sentence): {tokenizer.convert_ids_to_tokens(tokenized_inputs['input_ids'][0])}")
    
    tokenized_labels = {feature: [] for feature in tagset.keys()}

    for i, label_dicts in enumerate(examples["labels"]): # for each sentence
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        
        # Debug: Print word_ids mapping for first sentence
        #if i == 0:
        #    print("\n=== Word IDs Mapping (first sentence) ===")
        #    print("Word IDs:", word_ids)
        #    print("Token to word_id mapping:")
        #    tokens = tokenizer.convert_ids_to_tokens(tokenized_inputs['input_ids'][i])
        #    for token, word_id in zip(tokens, word_ids):
        #        print(f"Token: {token:15} -> Word ID: {word_id}")
        
        previous_word_idx = None
        feature_labels = {feature: [] for feature in tagset.keys()}
        
        for word_idx in word_ids:
            if word_idx is None:
                # Add -100 for each feature for special tokens
                for feature in tagset.keys():
                    feature_labels[feature].append(-100)
            elif word_idx != previous_word_idx:
                # Add actual labels for the first token of each word
                for feature in tagset.keys():
                    feature_labels[feature].append(label_dicts[feature][word_idx])
            else:
                # Add -100 for each feature for subsequent subword tokens
                for feature in tagset.keys():
                    feature_labels[feature].append(-100)
            previous_word_idx = word_idx

        # Add this example's labels to the main lists
        for feature in tagset.keys():
            tokenized_labels[feature].append(feature_labels[feature])
    
    # Update the inputs with all features' labels
    tokenized_inputs.update(tokenized_labels)
    return tokenized_inputs
'''

def tokenize_and_align_labels(examples, tokenizer, tagset, predict_on="first_tok"):
    """
    Tokenizes input text and aligns the labels with the tokenized output.

    predict_on options:
        - "first_tok": assign label to first subword of each word
        - "last_tok": assign label to last subword of each word
        - "mean_pool": return word-level labels, model must pool subwords
    """
    tokenized_inputs = tokenizer(
        examples["tokens"], truncation=True, is_split_into_words=True, max_length=512
    )

    tokenized_labels = {feature: [] for feature in tagset.keys()}
    #word_labels = {feature: [] for feature in tagset.keys()} if predict_on == "mean_pool" else None
    #all_word_ids = [] if predict_on == "mean_pool" else None

    #for feature in tagset.keys():

    #    for i, sent_labels in enumerate(examples[feature]):
    #        word_ids = tokenized_inputs.word_ids(batch_index=i)
    #       previous_word_idx = None
            

    #        for tok_idx, word_idx in enumerate(word_ids):
    #            if word_idx is None:
                    
    #for i, label_dicts in enumerate(examples["labels"]):  # each sentence
    for i in range(len(examples["tokens"])): 
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        feature_labels = {feature: [] for feature in tagset.keys()}

        # bookkeeping for last_tok
        word_to_token_positions = {}

        for tok_idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                # special tokens
                for feature in tagset.keys():
                    feature_labels[feature].append(-100)
            else:
                word_to_token_positions.setdefault(word_idx, []).append(tok_idx)

                if predict_on == "first_tok":
                    if word_idx != previous_word_idx:
                        for feature in tagset.keys():
                            feature_labels[feature].append(examples[feature][i][word_idx])
                    else:
                        for feature in tagset.keys():
                            feature_labels[feature].append(-100)

                elif predict_on == "last_tok":
                    # fill with -100 for now, fix last later
                    for feature in tagset.keys():
                        feature_labels[feature].append(-100)

                elif predict_on == "mean_pool":
                    # assign the word’s label to *every* subword
                    for feature in tagset.keys():
                        feature_labels[feature].append(examples[feature][i][word_idx])

            previous_word_idx = word_idx

        # Fix last_tok: overwrite last subword position for each word
        if predict_on == "last_tok":
            for word_idx, positions in word_to_token_positions.items():
                last_pos = positions[-1]
                for feature in tagset.keys():
                    feature_labels[feature][last_pos] = examples[feature][i][word_idx]

        for feature in tagset.keys():
            tokenized_labels[feature].append(feature_labels[feature])

        if predict_on == "mean_pool":
            # keep word_ids so collator/model can pool later
            if "word_ids" not in tokenized_inputs:
                tokenized_inputs["word_ids"] = []
            tokenized_inputs["word_ids"].append(word_ids)

    tokenized_inputs.update(tokenized_labels)
    #tokenized_inputs["labels"] = tokenized_labels

    #print(tokenized_inputs.keys())
    # debug: print first sentence and its labels
    if DEBUG:
        print('First sentence (tok label, tok label, ...):')
        input_ids = tokenized_inputs["input_ids"][0]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        for tok, label in zip(tokens, tokenized_labels["upos"][0]):
            print(f"{tok} {label}, ", end="")
        print()

    if DEBUG:
    # Pick the first sentence and one feature to debug
        feature = "upos"   # or any key from your tagset
        tokens = tokenizer.convert_ids_to_tokens(tokenized_inputs["input_ids"][1])
        labels_for_feature = tokenized_labels[feature][1]   # first sentence

        print("\n=== Debug: aligned labels for 2nd sentence ===")
        for tok, lab in zip(tokens, labels_for_feature):
            print(f"{tok:15} -> {lab}")
        print("==============================================\n")
    '''
    if predict_on == "mean_pool":
        if DEBUG:
            for feature in tagset.keys():
                values = word_labels[feature]
                print(feature, "num_sentences:", len(values))
        
        #tokenized_inputs["word_ids"] = all_word_ids
        #tokenized_inputs["word_labels"] = word_labels
        #for feature in tagset.keys():
        #    tokenized_inputs[f"word_labels_{feature}"] = word_labels[feature]
        
        all_word_ids = [tokenized_inputs.word_ids(batch_index=i) for i in range(len(examples["tokens"]))]
        max_words = max(len(w) for w in all_word_ids)

        # pad word_ids
        tokenized_inputs["word_ids"] = [w + [-1] * (max_words - len(w)) for w in all_word_ids]

        # pad word-level labels
        for feature in tagset.keys():
            tokenized_inputs[f"word_labels_{feature}"] = [
                labels[feature] + [-100] * (max_words - len(labels[feature]))
                for labels in examples["labels"]
            ]
    
    if predict_on == "mean_pool" and DEBUG:
        print("First sentence (word_id | token | word_label):")
        input_ids = tokenized_inputs["input_ids"][0]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        # grab the word-level labels (example for "upos")
        word_labels_upos = tokenized_inputs["word_labels_upos"][0]

        for word_id, token in zip(tokenized_inputs["word_ids"][0], tokens):
            if word_id is None or word_id < 0:
                print(f"None | {token:15} | (special/pad)")
            else:
                label = word_labels_upos[word_id]
                print(f"{word_id:>3} | {token:15} | {label}")
    '''
    #print("Returning keys:", tokenized_inputs.keys())
    return tokenized_inputs

def morph_processor(sentence, tagset):
    """
    Processes a sentence to extract tokens and their corresponding morph labels.
    """
    sent_tokens = [token["form"] for token in sentence]
    sent_labels = [token["feats"] for token in sentence]
    sent_pos_labels = [token["upos"] for token in sentence]

    # feat str will be missing features when that feature has no value;
    # so we will add those back as feat=None
    for i, label in enumerate(sent_labels):
        if label is None: # label is feat label
            new_label = {feat: "None" for feat in tagset}
            new_label["upos"] = sent_pos_labels[i]
            sent_labels[i] = new_label
        
        else:
            new_label = {}
            for feat in tagset:
                if feat in label:
                    new_label[feat] = label[feat]
                elif feat == "upos":
                    new_label[feat] = sent_pos_labels[i]
                else:
                    new_label[feat] = "None"
            sent_labels[i] = new_label
    
    return sent_tokens, sent_labels

def parse_tagset(tagset_file):
    with open(tagset_file, "r", encoding="utf-8") as file:
        lines = file.readlines()
    
    tagset = {} # feature -> [values]
    current_feat = None
    for line in lines:

        if line.startswith("#"):
            _, feat = line.strip().split()
            tagset[feat] = []
            current_feat = feat
        
        elif line == "\n":
            current_feat = None
        
        else:
            val, index = line.strip().split()
            tagset[current_feat].append(val)

    # remove 'upos'; only want to do morph feats 
    #tagset.pop('upos')
    
    return tagset

def get_compute_metrics(id2label, predict_on="first_tok"):
    def compute_metrics(eval_preds):
        #print("Computing metrics with input type:", type(eval_preds))
        #print("Input components:", [type(p) for p in eval_preds])
        
        logits_per_head = eval_preds.predictions
        labels = eval_preds.label_ids
        
        if labels is None:
            #print("Warning: No labels provided to compute_metrics")
            return {'overall_accuracy': 0.0}  # Return dummy metrics
            
        if predict_on == "mean_pool":
            # peel off word_ids (last element)
            *labels, word_ids = labels

            collapsed_labels = []
            for lab in labels:  # one [B, S] per head
                lab_tensor = torch.as_tensor(lab, dtype=torch.long)
                wid_tensor = torch.as_tensor(word_ids, dtype=torch.long)
                collapsed = collapse_labels(lab_tensor, wid_tensor, pad_value=-100).cpu().numpy()
                collapsed_labels.append(collapsed)
            labels = collapsed_labels

        
        # For predictions and true labels
        pred_dicts = []  # Will store list of dictionaries for each token
        true_dicts = []

        all_pred_pos = [] # separate from morph feats
        all_true_pos = []
        
        #for token_idx in range(feature_labels.shape[0]):  
        for sent_idx in range(labels[0].shape[0]): # For each sentence

            for pos_idx in range(labels[0].shape[1]):  # For each label (should align with # of words)
                # values for this token
                true_morph, pred_morph = {}, {}
                true_pos, pred_pos = '', ''

                # skip this token if it's pad/special/ignore 
                if labels[0][sent_idx][pos_idx] == -100:
                    continue

                for feature_idx, feature in enumerate(TAGSET.keys()):
                    predictions = logits_per_head[feature_idx]
                    feature_labels = labels[feature_idx]
                    #print('id2label in compute_metrics: ', id2label)
                    # Get prediction and true label for this token
                    pred_val = id2label[feature][np.argmax(predictions[sent_idx][pos_idx])]
                    true_val = id2label[feature][feature_labels[sent_idx][pos_idx]]
                    
                    if feature == 'upos':
                        true_pos = true_val
                        pred_pos = pred_val
                    else:
                        true_morph[feature] = true_val
                        pred_morph[feature] = pred_val

                # add this token's values to the lists
                true_dicts.append(true_morph)
                pred_dicts.append(pred_morph)
                all_true_pos.append(true_pos)
                all_pred_pos.append(pred_pos)



        true_morph_strs = [str(true) for true in true_dicts]
        pred_morph_strs = [str(pred) for pred in pred_dicts]

        feat_to_preds = {feat: [] for feat in TAGSET.keys()}
        feat_to_trues = {feat: [] for feat in TAGSET.keys()}
        feat_to_preds['overall'] = pred_morph_strs
        feat_to_trues['overall'] = true_morph_strs

        for tok_idx in range(len(true_dicts)):
            for feat in TAGSET.keys():
                if feat == 'upos':
                    feat_to_preds[feat].append(all_pred_pos[tok_idx])
                    feat_to_trues[feat].append(all_true_pos[tok_idx])
                else:
                    feat_to_preds[feat].append(pred_dicts[tok_idx][feat])
                    feat_to_trues[feat].append(true_dicts[tok_idx][feat])
        
        # calculate per feature metrics
        results = {}
        for feature in feat_to_trues.keys():
            feat_trues = feat_to_trues[feature]
            feat_preds = feat_to_preds[feature]
            feat_labels = TAGSET[feature] if feature != 'overall' else None
            
            # accuracy 
            accuracy = accuracy_score(feat_trues, feat_preds)
            results[f'{feature}_accuracy'] = accuracy

            if feature == 'overall': # only need acc for this
                continue
            
            # macro averaged metrics
            f1 = f1_score(feat_trues, feat_preds, average='macro', labels=feat_labels)
            precision = precision_score(feat_trues, feat_preds, average='macro', labels=feat_labels)
            recall = recall_score(feat_trues, feat_preds, average='macro', labels=feat_labels)

            results[f'{feature}_macro-f1'] = f1
            results[f'{feature}_macro-precision'] = precision
            results[f'{feature}_macro-recall'] = recall

            # weighted metrics
            f1 = f1_score(feat_trues, feat_preds, average='weighted', labels=feat_labels)
            precision = precision_score(feat_trues, feat_preds, average='weighted', labels=feat_labels)
            recall = recall_score(feat_trues, feat_preds, average='weighted', labels=feat_labels)

            results[f'{feature}_weighted-f1'] = f1
            results[f'{feature}_weighted-precision'] = precision
            results[f'{feature}_weighted-recall'] = recall

        #print("Computed metrics overall acc:", results['overall_accuracy']) 
        return results
    
    return compute_metrics

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default=BASE_PATH + "/scripts/finetuning_scripts/morph_tagging/morph_config.py")
    parser.add_argument("--tagset_file", type=str, default=BASE_PATH + "/data/finetuning_data/converted_treebanks/morph.tagset")
    
    # train/val/test files: str to match with glob, or list of strs (paths to each file)
    parser.add_argument("--train_files", default=BASE_PATH + "/data/finetuning_data/converted_treebanks/ud/*train.conllu")
    parser.add_argument("--val_files", default=BASE_PATH + "/data/finetuning_data/converted_treebanks/ud/*dev.conllu")
    parser.add_argument("--test_files", default=BASE_PATH + "/data/finetuning_data/converted_treebanks/ud/*test.conllu")

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--metric_for_best_model", type=str, default="overall_accuracy") # or "eval_loss"
    parser.add_argument("--predict_on", type=str, choices=["first_tok", "last_tok", "mean_pool"], default="first_tok")
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    args = parser.parse_args()

    # load config
    with open(args.config_file, "r") as file:
        config = file.read()
    exec(config)

    print('batch_size:', args.batch_size)
    print('metric_for_best_model:', args.metric_for_best_model)
    
    tagset= parse_tagset(args.tagset_file)
    global TAGSET
    TAGSET = tagset
    print('Tagset:', TAGSET)
    # create feat to id mapping
    global FEAT_TO_ID
    FEAT_TO_ID = {feat: i for i, feat in enumerate(TAGSET.keys())}

    print('predict_on:', args.predict_on)
    #if args.predict_on != "first_tok":
    #    WANDB_EXP_NAME = f"{WANDB_EXP_NAME}_{args.predict_on}"

    # check if need to use pre segmented data
    if SEGMENTED_DATA:
        print('Using pre segmented data')
        train_files = glob.glob(BASE_PATH + f"/data/finetuning_data/converted_treebanks/ud_with_segs/derivations={DERIVATIONS}_take-first={TAKE_FIRST}_use-predicted-pos={PRED_POS}/*train.conllu")
        val_files = glob.glob(BASE_PATH + f"/data/finetuning_data/converted_treebanks/ud_with_segs/derivations={DERIVATIONS}_take-first={TAKE_FIRST}_use-predicted-pos={PRED_POS}/*dev.conllu")
        test_files = glob.glob(BASE_PATH + f"/data/finetuning_data/converted_treebanks/ud_with_segs/derivations={DERIVATIONS}_take-first={TAKE_FIRST}_use-predicted-pos={PRED_POS}/*test.conllu")
    else:
        print('Using non-segmented data')

        # prepare data
        if isinstance(args.train_files, str):
            train_files = glob.glob(args.train_files)
        else:
            train_files = args.train_files
        if isinstance(args.val_files, str):
            val_files = glob.glob(args.val_files)
        else:
            val_files = args.val_files
        if isinstance(args.test_files, str):
            test_files = glob.glob(args.test_files)
        else:
            test_files = args.test_files

    # filter out LASLA files (have upper case letters in name)
    #train_files = [file for file in train_files if file.split('/')[-1].islower()]
    #val_files = [file for file in val_files if file.split('/')[-1].islower()]
    #test_files = [file for file in test_files if file.split('/')[-1].islower()]
    train_files = [file for file in train_files if file.split('/')[-1].startswith('MM')]
    val_files = [file for file in val_files if file.split('/')[-1].startswith('MM')]
    test_files = [file for file in test_files if file.split('/')[-1].startswith('MM')]
    print('train_files:', train_files)
    print('val_files:', val_files)
    print('test_files:', test_files)

    processor = partial(morph_processor, tagset=TAGSET)
    train_sentences, train_labels = prepare_data(train_files, processor)
    val_sentences, val_labels = prepare_data(val_files, processor)
    test_sentences, test_labels = prepare_data(test_files, processor)

    # also get test results per file 
    test_sents_per_file = {}
    test_labels_per_file = {}
    for file in test_files:
        name = file.split('/')[-1]
        file_sents, file_labels = prepare_data([file], processor)
        test_sents_per_file[name] = file_sents
        test_labels_per_file[name] = file_labels

    # for debugging: only use first 100 sentences
    if DEBUG:
        train_sentences = train_sentences[:100]
        val_sentences = val_sentences[:100]
        test_sentences = test_sentences[:100]
        train_labels = {feat: train_labels[feat][:100] for feat in train_labels}
        val_labels = {feat: val_labels[feat][:100] for feat in val_labels}
        test_labels = {feat: test_labels[feat][:100] for feat in test_labels}
    
    # print first sentence
    print('Example sentence:')
    print(val_sentences[0])
    print(val_labels['upos'][0])
    print('--------------------------------')

    # create dataset
    print('Creating dataset...')
    features = Features({
        "tokens": Sequence(Value("string")),
        **{feat: Sequence(ClassLabel(names=values)) for feat, values in TAGSET.items()}
    })

    train_dataset = Dataset.from_dict(
        {"tokens": train_sentences, **train_labels},
        features=features
    )
    val_dataset = Dataset.from_dict(
        {"tokens": val_sentences, **val_labels},
        features=features
    )
    test_dataset = Dataset.from_dict(
        {"tokens": test_sentences, **test_labels},
        features=features
    )
    test_datasets = {}
    for file in test_files:
        name = file.split('/')[-1]
        test_datasets[name] = Dataset.from_dict(
            {"tokens": test_sents_per_file[name], **test_labels_per_file[name]},
            features=features
        )

    label2id = {
        feature: {label: i for i, label in enumerate(values)}
        for feature, values in TAGSET.items()
    }
    id2label = {
        feature: dict(enumerate(values))
        for feature, values in TAGSET.items()
    }
    datasets = DatasetDict({
        "train": train_dataset, 
        "validation": val_dataset, 
        "test": test_dataset,
        **test_datasets
    })

    print("train: {} sentences, {} labels, example: {} -> {}".format(
        len(train_sentences),
        len(train_labels['upos']),
        train_sentences[0],
        train_labels['upos'][0],
    ))
    print("validation: {} sentences, {} labels, example: {} -> {}".format(
        len(val_sentences),
        len(val_labels['upos']),
        val_sentences[0],
        val_labels['upos'][0],
    ))
    print("test: {} sentences, {} labels, example: {} -> {}".format(
        len(test_sentences),
        len(test_labels['upos']),
        test_sentences[0],
        test_labels['upos'][0],
    ))

    for name in test_datasets:
        print(f"Test file: {name}")
        print('sentences:', len(test_datasets[name]))
        n_labels = sum(len(sent) for sent in test_labels_per_file[name]['upos'])
        print('labels:', n_labels)
        #print(f"Test sentences: {test_datasets[name][:10]}")
        #print(f"Test labels: {test_labels_per_file[name][:10]}")
        print('--------------------------------')


    # Set up training
    print('Initializing training...')
    training_args = TrainingArguments(
        output_dir=output_dir, # defined in config
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=15,
        weight_decay=0.01,
        evaluation_strategy="steps",
        save_strategy="steps",
        eval_steps=100,
        logging_steps=50,
        load_best_model_at_end=True,
        #metric_for_best_model="overall_accuracy",
        metric_for_best_model=args.metric_for_best_model,
        save_total_limit=2,
        report_to="wandb",
        run_name=WANDB_EXP_NAME, # defined in config,
        do_eval=True,
        remove_unused_columns=False,

    )

    # Initialize model
    model_config = AutoConfig.from_pretrained(model_name_or_path)
    #model_config.hidden_dropout_prob = args.dropout
    model_config.label2id = label2id
    model_config.id2label = id2label
    print('model_config:', model_config)
    model = BertForMultiHeadTokenClassification.from_pretrained(
        model_name_or_path, # defined in config
        config=model_config,
        num_heads=len(TAGSET),
        num_labels_per_head=[len(values) for values in TAGSET.values()],
        predict_on=args.predict_on
    )
    if DEBUG: print(model.bert.embeddings.word_embeddings.weight[:2, :5])
    # Initialize tokenizer
    if TOKENIZER == 'bowphs/laberta':
        # laberta tokenizer requires add_prefix_space=True to use with 
        # pretokenized data
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, add_prefix_space=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    # Create datasets
    tokenized_datasets = datasets.map(
        partial(tokenize_and_align_labels, tokenizer=tokenizer, tagset=TAGSET, predict_on=args.predict_on),
        batched=True,
        load_from_cache_file=False
    )

    # Initialize trainer
    trainer = MultiHeadTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=DataCollatorForMultiHeadTokenClassification(tokenizer, tagset=TAGSET, predict_on=args.predict_on),
        tokenizer=tokenizer,
        compute_metrics=get_compute_metrics(id2label, predict_on=args.predict_on)
    )

    # Train and evaluate
    wandb.init(project="morph-tagging", name=WANDB_EXP_NAME)
    trainer.train()
    evaluation = trainer.evaluate()
    print("Evaluation results:", evaluation)

    # test eval
    compute_metrics = get_compute_metrics(id2label, predict_on=args.predict_on)
    print("Running test evaluation...")
    predictions = trainer.predict(tokenized_datasets["test"])
    preds_per_file = {}
    for file in test_files:
        name = file.split('/')[-1]
        preds_file = trainer.predict(tokenized_datasets[name])
        preds_per_file[name] = preds_file

    # Compute metrics with our modified prediction output
    test_eval = compute_metrics(predictions)
    print("Test results:", test_eval)
    results_per_file = {}
    for file in test_files:
        name = file.split('/')[-1]
        results_per_file[name] = compute_metrics(preds_per_file[name])
        print('--------------------------------')
        print(f"Test results for {name}:", results_per_file[name])
    
    date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    df = pd.DataFrame([test_eval])
    log_file = BASE_PATH + f"/logs/morph_logs/{date}_overall_{WANDB_EXP_NAME}.csv"
    df.to_csv(log_file, index=False)
    print(f"Logged results to {log_file}")

    for res in results_per_file:
        df = pd.DataFrame([results_per_file[res]])
        name = res.split('.')[0]
        log_file = BASE_PATH + f"/logs/morph_logs/{date}_{name}_{WANDB_EXP_NAME}.csv"
        df.to_csv(log_file, index=False)
        print(f"Logged results to {log_file}")


    # Save the model
    trainer.save_model(output_dir)