import sys
import logging
import warnings
import glob
import argparse
from functools import partial
import numpy as np
import torch
from transformers import AutoTokenizer, TrainingArguments
from conllu import parse
import copy
from models import (
    BertForMultiHeadTokenClassification, 
    BertConfigForMultiHeadTokenClassification, 
    MultiHeadTrainer,
    collapse_labels
)
from morph_tagging import (
    parse_tagset,
    prepare_data,
    morph_processor,
    tokenize_and_align_labels,
    DataCollatorForMultiHeadTokenClassification,
)
from morph_tagging import BASE_PATH
import re
from natsort import natsorted
import os, json
from sklearn.metrics import classification_report

from datasets import Dataset, Features, Sequence, ClassLabel, Value

DEBUG = True
'''
def predict_morphology(model, tokenizer, sentences, tagset, batch_size=8):
    """
    Generate predictions for a list of sentences using the fine-tuned model.
    Returns predictions in the same format as the original labels.
    """
    # Prepare data in the format expected by the model
    dataset_dict = {
        "tokens": sentences,
        "labels": [{feat: ["None"] * len(sent) for feat in tagset.keys()} for sent in sentences]
    }
    
    # Tokenize
    tokenized_inputs = tokenize_and_align_labels(dataset_dict, tokenizer, tagset)
    labels = tokenized_inputs.pop("labels")  # Extract labels before processing
    
    # Convert string labels to indices
    for feat in tagset.keys():
        for i in range(len(labels[feat])):
            labels[feat][i] = [
                model.config.label2id[feat][label] if label != -100 else -100 
                for label in labels[feat][i]
            ]
    
    # Add labels back
    tokenized_inputs["labels"] = labels
    
    # Create DataLoader with our custom collator
    data_collator = DataCollatorForMultiHeadTokenClassification(tokenizer)
    
    # Process in batches
    all_predictions = {feat: [] for feat in tagset.keys()}
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            batch_inputs = {
                k: tokenized_inputs[k][i:i+batch_size] for k in tokenized_inputs.keys()
            }
            # Convert batch to list of dicts (one per example)
            batch = data_collator([
                {k: v[j] for k, v in batch_inputs.items()}
                for j in range(len(next(iter(batch_inputs.values()))))
            ])
            
            # Move to same device as model
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            outputs = model(**batch)
            logits_per_head = outputs.logits
            
            # Process predictions for each feature
            for feat_idx, feature in enumerate(tagset.keys()):
                feat_logits = logits_per_head[feat_idx]
                feat_preds = torch.argmax(feat_logits, dim=-1)
                
                # Convert to labels
                feat_labels = []
                for b_idx, preds in enumerate(feat_preds):
                    previous_word_id = None
                    batch_labels = []
                    for pred, word_id in zip(preds, tokenized_inputs.word_ids(b_idx)):
                        if word_id is not None and word_id != previous_word_id:
                            batch_labels.append(model.config.id2label[feature][pred.item()])
                        previous_word_id = word_id
                    feat_labels.append(batch_labels)
                
                all_predictions[feature].extend(feat_labels)
                
    return all_predictions
'''
def write_predictions_to_conllu(input_file, output_file, predictions, tokenizer_outputs=None, tokenizer=None):
    """
    Write predictions back to CoNLL-U format, preserving all original information
    but updating the FEATS column with predicted morphological features.
    Now also adds subword tokenization info in MISC field.
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        sentences = parse(f.read())
    
    # Update the FEATS and MISC columns for each sentence
    for sent_idx, sentence in enumerate(sentences):
        # Get subwords for this sentence if available
        subwords = None
        if tokenizer_outputs is not None and tokenizer is not None:
            # Get tokens for this sentence from the dataset
            tokens = tokenizer_outputs[sent_idx]['tokens']
            
            # Tokenize directly to get the tokenizer output object
            tokenized = tokenizer(
                tokens, 
                truncation=True, 
                is_split_into_words=True,
                max_length=512
            )
            
            input_ids = tokenized['input_ids']
            tokens = tokenizer.convert_ids_to_tokens(input_ids)
            word_ids = tokenized.word_ids()
            
            # Group subwords by word_id
            subword_groups = {}
            for subword, word_id in zip(tokens, word_ids):
                if word_id is not None:  # Skip special tokens
                    if word_id not in subword_groups:
                        subword_groups[word_id] = []
                    subword_groups[word_id].append(subword)
        
        for token_idx, token in enumerate(sentence):
            # Update FEATS
            new_feats = {}
            for feat, feat_preds in predictions.items():
                if feat_preds[sent_idx][token_idx] != "None":
                    new_feats[feat] = feat_preds[sent_idx][token_idx]
            
            # Update token's feats
            token['feats'] = new_feats if new_feats else None
            
            # Update MISC with subword info
            token_subwords = subword_groups.get(token_idx, [])
            if token_subwords:
                token['misc'] = {'Subwords': ' '.join(token_subwords)}
            else:
                token['misc'] = None
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for sentence in sentences:
            f.write(sentence.serialize())

def get_compute_metrics(id2label, predict_on="first_tok"):
    def compute_metrics(eval_preds, tokenized_dataset=None, tokenizer=None):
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

            # debug: what is word ids and labels for first sentence, before collapsing
            print('before label collapsing:')
            print(f'word_ids[1] (shape: {len(word_ids[1])}): {word_ids[1]}')
            print(f'labels[first feature][2nd sentence] (shape: {labels[0][1].shape}): {labels[0][1]}')
            
            sent_token_ids = tokenized_dataset[1]['input_ids']
            sent_tokens = tokenizer.convert_ids_to_tokens(sent_token_ids)
            print(f'sent_tokens (shape: {len(sent_tokens)}): {sent_tokens}')
            for tok, wid, lab in zip(sent_tokens, word_ids[1], labels[0][1]):
                print(f"{tok:12} wid={wid:2} lab={lab}")
            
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
        
        print(f'len(labels): {len(labels)}')
        print('labels[0].shape: ', labels[0].shape)
        #for token_idx in range(feature_labels.shape[0]):  
        for sent_idx in range(labels[0].shape[0]): # For each sentence
            sentence_words = tokenized_dataset[sent_idx]['tokens'] # list of words (input before tokenizing)
            if predict_on != "mean_pool":
                word_ids = tokenizer(sentence_words, is_split_into_words=True, add_special_tokens=False).word_ids()
            sent_token_ids = tokenized_dataset[sent_idx]['input_ids']
            sent_tokens = tokenizer.convert_ids_to_tokens(sent_token_ids)

            # remove cls/sep tokens
            #sent_tokens = [tok for tok in sent_tokens if tok not in ['[CLS]', '[SEP]']]

            if DEBUG:
                print()

                print(f'sentence_words: {sentence_words}')
                print(f'sent_tokens: {sent_tokens}')
                print(f'word_ids (shape: {len(word_ids[sent_idx])}): {word_ids[sent_idx]}')
                print(f'labels[first feat][sent_idx] (shape: {labels[0][sent_idx].shape}): {labels[0][sent_idx]}')
                print(f'logits_per_head[first feat][sent_idx] shape: {logits_per_head[0][sent_idx].shape}')

            for pos_idx in range(labels[0].shape[1]):  # For each label (should align with # of words)
                # values for this token
                true_morph, pred_morph = {}, {}
                true_pos, pred_pos = '', ''

                
                
                # skip this token if it's pad/special/ignore 
                if labels[0][sent_idx][pos_idx] == -100:
                    continue
                #word = sentence_words[pos_idx]
                for feature_idx, feature in enumerate(TAGSET.keys()):
                    predictions = logits_per_head[feature_idx]
                    feature_labels = labels[feature_idx]
                    #print('id2label in compute_metrics: ', id2label)
                    # Get prediction and true label for this token
                    pred_val = id2label[feature][str(np.argmax(predictions[sent_idx][pos_idx]))]
                    true_val = id2label[feature][str(feature_labels[sent_idx][pos_idx])]
                    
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

                if DEBUG:
                    print(f'subtoken: {sent_tokens[pos_idx]}')

                    print(f'  true_morph: {true_morph}')
                    print(f'  pred_morph: {pred_morph}')
                    print(f'  true_pos: {true_pos}')
                    print(f'  pred_pos: {pred_pos}')
                    

        
        # Calculate overall morph accuracy
        #correct = sum(1 for pred, true in zip(pred_dicts, true_dicts) 
        #            if str(pred) == str(true))
        #total = len(true_dicts)
        #acc = correct / total if total > 0 else 0
        #print(f'overall accuracy: {acc}')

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
            
            report = classification_report(feat_trues, feat_preds, output_dict=True, labels=feat_labels)
            results[feature] = report
        

        print("Computed metrics overall accuracy:", results['overall']['accuracy'])
        return results
    
    return compute_metrics

def main():
    parser = argparse.ArgumentParser()
    #parser.add_argument("--model_name", type=str, required=True,
    #                   help="Path to the fine-tuned model directory")
    parser.add_argument("--model_path", type=str, default=BASE_PATH + "/hf_models/finetuned/morph_taggers",
                       help="Path to the fine-tuned model directory")
    parser.add_argument("--test_files", type=str, default=BASE_PATH + "/data/finetuning_data/converted_treebanks/ud/*test.conllu",
                       help="Path pattern to test files (will be used with glob)")
    parser.add_argument("--output_dir", type=str, default=BASE_PATH + "/data/finetuning_data/converted_treebanks/ud_predictions",
                       help="Directory to save prediction files")
    parser.add_argument("--tagset_file", type=str, default=BASE_PATH + "/data/finetuning_data/converted_treebanks/morph.tagset",
                       help="Path to the morphological tagset file")
    parser.add_argument("--use_best_checkpoint", action='store_true',
                       help="Use the best checkpoint instead of the latest checkpoint")
    parser.add_argument("--use_last_checkpoint", action='store_true',
                       help="Use the last checkpoint instead of the best checkpoint")
    args = parser.parse_args()

    predict_on = "mean_pool"
    checkpoint = 500690
    model_idx = 7

    model_names = [ # pretrained base names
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
    for i in range(len(model_names)):
        model_name = model_names[i]
        new_name = model_name + "_checkpoint-" + str(checkpoint) + "_finetune-morph_predict-on-" + predict_on
        model_names[i] = new_name
        
        
    model_name = f'laberta_finetune_{predict_on}'
    
    # Load tagset first (needed for processing data)
    global TAGSET, id2label
    TAGSET = parse_tagset(args.tagset_file)
    print('tagset: ', TAGSET)

    #for model_name in model_names:
    for model_name in [model_name]:
        print('--------------------------------')
        print('model_name: ', model_name)
        # Load model and tokenizer
        full_model_path = args.model_path + "/" + model_name

        #if args.use_best_checkpoint:
        #    # there are only 3 checkpoints saved, and it should be
        #    # the checkpoint that is not number 90k or 90465
        #    for checkpoint in all_checkpoints:
        #        if "90000" not in checkpoint and "90465" not in checkpoint:
        #            full_model_path = checkpoint
        #            break
        if args.use_last_checkpoint:
            all_checkpoints = natsorted(glob.glob(full_model_path + "/checkpoint-*"))
            full_model_path = all_checkpoints[-1]

        print('full_model_path: ', full_model_path)
        
        # Load config directly from json to bypass AutoConfig's conversion
        with open(os.path.join(full_model_path, "config.json")) as f:
            config_dict = json.load(f)
        
        # Create config without the label mappings first
        #config_dict_no_labels = {k:v for k,v in config_dict.items() 
        #                       if k not in ['label2id', 'id2label']}
        config = BertConfigForMultiHeadTokenClassification(**config_dict)
        
        # Create model
        model = BertForMultiHeadTokenClassification.from_pretrained(
            full_model_path,
            config=config,
            num_heads=len(TAGSET),
            num_labels_per_head=[len(values) for values in TAGSET.values()],
            predict_on=predict_on
        )
        tokenizer = AutoTokenizer.from_pretrained(full_model_path)
        # Get predictions
        trainer = MultiHeadTrainer(
            model=model,
            args=TrainingArguments(output_dir="/tmp/", per_device_eval_batch_size=8, report_to="none", remove_unused_columns=False),
            data_collator=DataCollatorForMultiHeadTokenClassification(tokenizer, tagset=TAGSET, predict_on=predict_on),
            tokenizer=tokenizer
        )
        
        # Set the label mappings after creation
        #model.config.label2id = config_dict['label2id']
        #model.config.id2label = config_dict['id2label']
        
        print('model.config.id2label: ', model.config.id2label)
        
        # figure out tokenizer args and correct test files
        if args.use_last_checkpoint:
            # need model name, not checkpoint name
            model_base_name = full_model_path.split("/")[-2]
        else:
            model_base_name = full_model_path.split("/")[-1]
        
        print('model_base_name: ', model_base_name)
        if "PreTok-MorphSplit" in model_base_name: # need to use segmented test files
            print('using segmented test files')
            morph_split_args = re.search(r'derivs-(False|True)_take-first-(False|True)_pred-pos-(False|True)', model_base_name)
            derivations = morph_split_args.group(1) if morph_split_args else 'False'
            take_first = morph_split_args.group(2) if morph_split_args else 'False'
            pred_pos = morph_split_args.group(3) if morph_split_args else 'True'
            test_files = glob.glob(BASE_PATH + f"/data/finetuning_data/converted_treebanks/ud_with_segs/derivations={derivations}_take-first={take_first}_use-predicted-pos={pred_pos}/*test.conllu")
        else:
            test_files = glob.glob(args.test_files)
        
        processor = partial(morph_processor, tagset=TAGSET)
        print('test_files: ', test_files)

        all_test_sents = []
        all_test_labels = []
        # Process each test file
        for test_file in test_files:
            if DEBUG and 'perseus' not in test_file:
                continue
            print(f"Processing {test_file}...")
            
            # Read and prepare data
            sentences, labels = prepare_data([test_file], processor)
            all_test_sents.extend(sentences)
            all_test_labels.extend(labels)
            
           # compute metrics for this file only 
            features = Features({
                "tokens": Sequence(Value("string")),
                **{feat: Sequence(ClassLabel(names=values)) for feat, values in TAGSET.items()}
            })

            test_dataset = Dataset.from_dict(
                {"tokens": sentences, **labels},  # new_labels["Case"] = [[1,0,...], [2,1,...], ...]
                features=features
            )
            tokenized_dataset = test_dataset.map(
                partial(tokenize_and_align_labels, tokenizer=tokenizer, tagset=TAGSET, predict_on=predict_on),
                batched=True,
                load_from_cache_file=False
            )

            print(tokenized_dataset[0].keys())
            print(tokenized_dataset[0])

            # get predictions
            predictions = trainer.predict(tokenized_dataset)

            # run compute_metrics
            results = get_compute_metrics(model.config.id2label, predict_on)(predictions, tokenized_dataset, tokenizer)

            # save results
            base_filename = test_file.split('/')[-1].split('.')[0]
            with open(BASE_PATH + f"/results/morph_tagging/{base_filename}_{model_base_name}.json", "w") as f:
                json.dump(results, f, indent=4)
        
        if DEBUG:
            return

        # run compute_metrics on all test files
        # create dataset
        features = Features({
            "tokens": Sequence(Value("string")),
            "labels": Sequence({
                feature: ClassLabel(names=values) 
                for feature, values in TAGSET.items()
            })
        })
        test_dataset = Dataset.from_dict(
            {"tokens": all_test_sents, "labels": all_test_labels},
            features=features
        )
        tokenized_dataset = test_dataset.map(
            partial(tokenize_and_align_labels, tokenizer=tokenizer, tagset=TAGSET, predict_on=predict_on),
            batched=True,
            load_from_cache_file=False
        )

        # get predictions
        predictions = trainer.predict(tokenized_dataset)

        # run compute_metrics
        results = get_compute_metrics(model.config.id2label, predict_on)(predictions, tokenized_dataset, tokenizer)

        # save results
        with open(BASE_PATH + f"/results/morph_tagging/overall_{model_base_name}.json", "w") as f:
            json.dump(results, f, indent=4)

        


if __name__ == "__main__":
    main()
