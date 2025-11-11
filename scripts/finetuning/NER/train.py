from datasets import load_dataset
import evaluate
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoConfig
import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
import torch
from argparse import ArgumentParser
import os, json, wandb, re
from torch.nn.utils.rnn import pad_sequence
from models import collapse_labels, TrainerWithWordIDs, TokenClassificationWithPooling

BASE_PATH = "latin-morpheme-tokenization"
DEBUG =True

class DebugCollator:
    def __init__(self, base_collator):
        self.base = base_collator
    def __call__(self, features):
        batch = self.base(features)
        labels = batch["labels"]
        mask   = batch.get("attention_mask", None)
        valid  = (labels != -100).sum().item()
        total  = labels.numel()
        msg = f"[DBG] supervised={valid}/{total}"
        if mask is not None:
            msg += f"  attn_mask_sum={mask.sum().item()}"
        print(msg)
        return batch

def data_collator_with_word_ids(features):
    # Extract lists
    input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
    attention_mask = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
    labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
    word_ids = [torch.tensor(f["word_ids"], dtype=torch.long) for f in features]

    # Dynamic pad
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    word_ids = pad_sequence(word_ids, batch_first=True, padding_value=-1)

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "word_ids": word_ids, 
    }
    return batch

def load_and_prepare_datasets(data_path, tokenizer, segmented_data=False, 
                            derivations="False", take_first="False", use_predicted_pos="True",
                            predict_on="first_tok"):
    # Determine file paths based on data type
    if segmented_data:
        pattern = f"derivations={derivations}_take-first={take_first}_use-pred-pos={use_predicted_pos}"
        train_file = f"{data_path}/{pattern}_train.json"
        val_file = f"{data_path}/{pattern}_validation.json"
        test_file = f"{data_path}/{pattern}_test.json"
    else:
        train_file = f"{data_path}/train.json"
        val_file = f"{data_path}/validation.json"
        test_file = f"{data_path}/test.json"

    data_paths = {
        "train": train_file,
        "validation": val_file,
        "test": test_file
    }
    
    # Verify files exist
    for filepath in data_paths.values():
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Could not find required dataset file: {filepath}")
    
    # Load raw datasets
    datasets = load_dataset("json", data_files=data_paths)
    #if DEBUG:
    #    for split in datasets:
    #        datasets[split] = datasets[split].select(range(100))
    
    def tokenize_and_align_labels(examples):
        """
        Tokenize input tokens and align word-level NER labels to token-level indices.
        predict_on: "first_tok", "last_tok", "mean_pool"
        """
        tokenized_inputs = tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=512,
            padding="max_length"
        )

        tokenized_labels = []
        word_ids_list = [] if predict_on == "mean_pool" else None

        for i in range(len(examples["tokens"])): 
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            sent_labels = []
            word_to_token_positions = {}

            for tok_idx, word_idx in enumerate(word_ids):
                if word_idx is None:
                    sent_labels.append(-100)
                else:
                    word_to_token_positions.setdefault(word_idx, []).append(tok_idx)

                    if predict_on == "first_tok":
                        if word_idx != previous_word_idx:
                            sent_labels.append(examples["tags"][i][word_idx])
                        else:
                            sent_labels.append(-100)

                    elif predict_on == "last_tok":
                        # fill with -100, fix later
                        sent_labels.append(-100)

                    elif predict_on == "mean_pool":
                        # assign same word label to every subword
                        sent_labels.append(examples["tags"][i][word_idx])

                previous_word_idx = word_idx

            # Fix last_tok alignment
            if predict_on == "last_tok":
                for word_idx, positions in word_to_token_positions.items():
                    last_pos = positions[-1]
                    sent_labels[last_pos] = examples["tags"][i][word_idx]

            tokenized_labels.append(sent_labels)

            if predict_on == "mean_pool":
                if "word_ids" not in tokenized_inputs:
                    tokenized_inputs["word_ids"] = []
                tokenized_inputs["word_ids"].append([
                    -1 if wid is None else wid for wid in word_ids
                ])

            # === DEBUG block ===
            if DEBUG and i < 2:  # print first 2 sentences
                words = examples["tokens"][i]
                print("\n=== DEBUG: Tokenization Example ===")
                print("Original words:", words)
                print("Subword tokens:", tokenizer.convert_ids_to_tokens(tokenized_inputs["input_ids"][i]))
                print("Word IDs:", word_ids)
                print("Labels:", sent_labels)
                print(f"predict_on={predict_on}")
                print("==================================")


        tokenized_inputs["labels"] = tokenized_labels
        return tokenized_inputs


    # Process and tokenize datasets
    tokenized_datasets = datasets.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=datasets["train"].column_names,
        load_from_cache_file=not DEBUG
    )
    
    return tokenized_datasets, data_paths



def get_compute_metrics(id2label, predict_on="first_tok"):
    def compute_metrics(eval_preds):
        metric = evaluate.load("seqeval")

        # Unpack predictions and labels
        logits = eval_preds.predictions
        labels = eval_preds.label_ids

        if DEBUG:
            print("DEBUG shapes:")
            print("type(labels):", type(labels))
            if isinstance(labels, list):
                print("len(labels):", len(labels))
            for i, l in enumerate(labels if isinstance(labels, list) else [labels]):
                print(f"label[{i}].shape:", getattr(l, "shape", "no shape"))

        # In the mean-pool case, labels = [labels, word_ids]
        if predict_on == "mean_pool":
            # The Trainer concatenates everything into one tuple, so peel them apart
            labels, word_ids = eval_preds.label_ids

            # Convert to tensors
            labels_tensor = torch.as_tensor(labels, dtype=torch.long)
            word_ids_tensor = torch.as_tensor(word_ids, dtype=torch.long)

            # Collapse token-level → word-level
            collapsed_labels = collapse_labels(
                labels_tensor,
                word_ids_tensor,
                pad_value=-100
            ).cpu().numpy()
            labels = collapsed_labels

        predictions = np.argmax(logits, axis=-1)

        if DEBUG:
            print("\n=== DEBUG: compute_metrics ===")
            print("Pred shape:", predictions.shape)
            print("Label shape:", np.array(labels).shape)
            print("Sample lengths (pred/label):",
                  [(len([p for p,l in zip(pred,lab) if l!=-100]), len([l for l in lab if l!=-100]))
                   for pred, lab in zip(predictions[:3], labels[:3])])
            print("Example labels:",
                  [id2label[l] for l in labels[0] if l != -100][:10])
            print("Example preds:",
                  [id2label[p] for (p, l) in zip(predictions[0], labels[0]) if l != -100][:10])
            print("predict_on:", predict_on)
            print("===============================")

        # Remove ignored index (-100) and map ids → label names
        true_predictions = [
            [id2label[p] for (p, l) in zip(pred_row, lab_row) if l != -100]
            for pred_row, lab_row in zip(predictions, labels)
        ]
        true_labels = [
            [id2label[l] for (p, l) in zip(pred_row, lab_row) if l != -100]
            for pred_row, lab_row in zip(predictions, labels)
        ]

        # Compute standard NER metrics
        results = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    return compute_metrics

def train_ner_model(
        
    model,
    tokenizer,
    tokenized_datasets,
    wandb_exp_name,
    compute_metrics,
    batch_size=16,
    num_epochs=3,
    learning_rate=2e-5,
    output_dir="./ner-results",
    predict_on="first_tok"
    ):
    
    wandb.init(project="latin-ner", name=wandb_exp_name)
    
    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="steps",
        save_strategy="steps",
        eval_steps=100,
        logging_steps=100,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        push_to_hub=False,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        report_to="wandb",
        run_name=wandb_exp_name, 
        do_eval=True,
        remove_unused_columns=False
    )
    
    # Initialize trainer
    data_collator = data_collator_with_word_ids if predict_on == "mean_pool" else DataCollatorForTokenClassification(tokenizer)
    if DEBUG:
        data_collator = DebugCollator(data_collator)
    trainer = TrainerWithWordIDs(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
    )
    
    # Train the model
    trainer.train()
    
    return trainer

def calculate_detailed_metrics(predictions, labels, id2label, prefix=""):
    flat_predictions = [id2label[p] for pred_seq in predictions for p in pred_seq]
    flat_labels = [id2label[l] for label_seq in labels for l in label_seq]

    # overall micro f1
    bio_report = classification_report(flat_labels, flat_predictions, output_dict=True)
    if 'micro avg' in bio_report:
        bio_f1 = bio_report['micro avg']['f1-score']
    elif 'accuracy' in bio_report:
        bio_f1 = bio_report['accuracy']
    else:
        raise ValueError("No valid F1 score found in classification report")
    
    # micro f1 for BI labels only
    bi_labels = list(id2label.values())
    bi_labels.remove('O')
    bi_report = classification_report(flat_labels, flat_predictions, output_dict=True, labels=bi_labels)
    print(bi_report)
    if 'micro avg' in bi_report:
        bi_f1 = bi_report['micro avg']['f1-score']
    elif 'accuracy' in bi_report:
        bi_f1 = bi_report['accuracy']
    else:
        raise ValueError("No valid F1 score found in classification report")
    
    results = {
        f"{prefix}micro_f1_bio": bio_f1,
        f"{prefix}micro_f1_bi_only": bi_f1,
    }

    # per entity f1
    entity_types = ["PERS", "LOC", "GRP"]
    f1s = []
    for entity_type in entity_types:
        entity_labels = ["B-" + entity_type, "I-" + entity_type]
        
        report = classification_report(flat_labels, flat_predictions, labels=entity_labels, output_dict=True)
        if 'micro avg' in report:
            micro_f1 = report['micro avg']['f1-score']
        elif 'accuracy' in report:
            micro_f1 = report['accuracy']
        else:
            raise ValueError("No valid F1 score found in classification report")
        f1s.append(micro_f1)
        results[f"{prefix}micro_f1_{entity_type}"] = micro_f1
    macro_f1 = sum(f1s) / len(f1s)
    results[f"{prefix}macro_f1_categories"] = macro_f1

    return results
    '''
    metric = evaluate.load("seqeval")
    
    # Convert to text labels for seqeval and keep as separate sequences
    true_predictions = [[id2label[p] for p in pred_seq] for pred_seq in predictions]
    true_labels = [[id2label[l] for l in label_seq] for label_seq in labels]
    
    # Calculate metrics for all labels
    results_all = metric.compute(predictions=true_predictions, references=true_labels)
    
    # Calculate metrics for only BI labels (exclude O)
    # Filter both predictions and labels based on where the TRUE label is not O
    bi_predictions = []
    bi_labels = []
    for pred_seq, label_seq in zip(true_predictions, true_labels):
        pred_filtered = []
        label_filtered = []
        for p, l in zip(pred_seq, label_seq):
            if l != 'O':  # Only keep positions where true label is not O
                pred_filtered.append(p)
                label_filtered.append(l)
        if label_filtered:  # Only add if we have any non-O labels
            bi_predictions.append(pred_filtered)
            bi_labels.append(label_filtered)
    
    if bi_predictions:
        results_bi = metric.compute(predictions=bi_predictions, references=bi_labels)
    else:
        results_bi = {"f1": 0.0}
    
    # Calculate per-category metrics
    categories = ['PERS', 'LOC', 'GRP']
    category_metrics = {}
    for cat in categories:
        # Filter based on true labels containing this category
        cat_predictions = []
        cat_labels = []
        for pred_seq, label_seq in zip(true_predictions, true_labels):
            pred_filtered = []
            label_filtered = []
            for p, l in zip(pred_seq, label_seq):
                if cat in l:  # Only keep positions where true label contains this category
                    pred_filtered.append(p)
                    label_filtered.append(l)
            if label_filtered:  # Only add if we have any labels for this category
                cat_predictions.append(pred_filtered)
                cat_labels.append(label_filtered)
        
        if cat_predictions:
            cat_results = metric.compute(predictions=cat_predictions, references=cat_labels)
            category_metrics[cat] = cat_results["overall_f1"]
        else:
            category_metrics[cat] = 0.0
    
    # Calculate macro F1 of the categories
    macro_f1 = sum(category_metrics.values()) / len(categories)
    
    return {
        f"{prefix}micro_f1_bio": results_all["overall_f1"],
        f"{prefix}micro_f1_bi_only": results_bi["overall_f1"],
        f"{prefix}f1_pers": category_metrics['PERS'],
        f"{prefix}f1_loc": category_metrics['LOC'],
        f"{prefix}f1_grp": category_metrics['GRP'],
        f"{prefix}macro_f1_categories": macro_f1
    }
    '''

def evaluate_model(trainer, test_dataset, test_filepath,output_dir, exp_name, id2label, predict_on="first_tok"):
    # Get predictions
    test_results = trainer.predict(test_dataset)
    predictions = np.argmax(test_results.predictions, axis=-1)
    labels = test_results.label_ids

    if predict_on == "mean_pool":
        # Unpack and collapse labels to word-level
        labels, word_ids = labels
        labels_tensor = torch.as_tensor(labels, dtype=torch.long)
        word_ids_tensor = torch.as_tensor(word_ids, dtype=torch.long)

        collapsed_labels = collapse_labels(
            labels_tensor,
            word_ids_tensor,
            pad_value=-100
        ).cpu().numpy()
        labels = collapsed_labels
    
    # Get the original dataset features (before tokenization)
    original_dataset = load_dataset("json", data_files={"test": test_filepath})["test"]
    

    if DEBUG:
        print("\n=== DEBUG: evaluate_model ===")
        print("Pred shape:", predictions.shape, "Label shape:", np.array(labels).shape)
        print("Example 0 lens:",
              len([l for l in labels[0] if l != -100]),
              len(original_dataset[0]["tokens"]))
        print("Example 0 first 10 preds:",
              [id2label[p] for p,l in zip(predictions[0], labels[0]) if l != -100][:10])
        print("Example 0 first 10 labels:",
              [id2label[l] for l in labels[0] if l != -100][:10])
        print("=============================\n")

    # Process predictions and split into domains
    in_domain_preds = []
    in_domain_labels = []
    out_domain_preds = []
    out_domain_labels = []
    predictions_in_format = []
    
    for i, (pred, label) in enumerate(zip(predictions, labels)):
        # Filter out padding and subword predictions
        filtered_preds = [p for p, l in zip(pred, label) if l != -100]
        filtered_labels = [l for l in label if l != -100]
        
        # Add assertions to verify lengths match
        assert len(filtered_preds) == len(original_dataset[i]["tokens"]), \
            f"Mismatch in example {i}:\n" \
            f"Filtered predictions length: {len(filtered_preds)}\n" \
            f"Original tokens length: {len(original_dataset[i]['tokens'])}"
        assert len(filtered_labels) == len(original_dataset[i]["tokens"]), \
            f"Mismatch in example {i}:\n" \
            f"Filtered labels length: {len(filtered_labels)}\n" \
            f"Original tokens length: {len(original_dataset[i]['tokens'])}"

        # Split into domains based on ID
        # "Ovid" is out domain, since it's poetry and training data is prose
        if original_dataset[i]["id"].startswith("Ovid"):
            out_domain_preds.append(filtered_preds)  # Keep as separate sequence
            out_domain_labels.append(filtered_labels)
        else:
            in_domain_preds.append(filtered_preds)  # Keep as separate sequence
            in_domain_labels.append(filtered_labels)
        
        # Create entry in same format as input
        entry = {
            "id": original_dataset[i]["id"],
            "tokens": original_dataset[i]["tokens"],
            "tags": [int(p) for p in filtered_preds]  # Convert numpy.int64 to Python int
        }
        predictions_in_format.append(entry)
    
    # Calculate detailed metrics for each domain
    in_domain_metrics = calculate_detailed_metrics(
        in_domain_preds, in_domain_labels, id2label, prefix="in_domain_"
    )
    out_domain_metrics = calculate_detailed_metrics(
        out_domain_preds, out_domain_labels, id2label, prefix="out_domain_"
    )
    
    # Convert numpy values in metrics to Python native types
    def convert_metrics(metrics_dict):
        converted = {}
        for k, v in metrics_dict.items():
            if isinstance(v, (np.int32, np.int64)):
                converted[k] = int(v)
            elif isinstance(v, (np.float32, np.float64)):
                converted[k] = float(v)
            else:
                converted[k] = v
        return converted
    
    # Convert all metrics
    test_metrics = convert_metrics(test_results.metrics)
    in_domain_metrics = convert_metrics(in_domain_metrics)
    out_domain_metrics = convert_metrics(out_domain_metrics)
    
    # Combine all metrics
    all_metrics = {
        **test_metrics,
        **in_domain_metrics,
        **out_domain_metrics
    }
    
    # Save predictions and metrics
    output_data = {
        "metrics": all_metrics,
        "predictions": predictions_in_format,
        "true_labels": [list(map(int, labels)) for labels in original_dataset["tags"]]  # Convert numpy arrays to Python lists
    }
    
    # Print detailed metrics
    print("\nTest set results:")
    print("\nOverall metrics:")
    print(f"F1 Score: {test_results.metrics['test_f1']:.4f}")
    print(f"Precision: {test_results.metrics['test_precision']:.4f}")
    print(f"Recall: {test_results.metrics['test_recall']:.4f}")
    
    print("\nIn-domain metrics:")
    for k, v in in_domain_metrics.items():
        print(f"{k}: {v:.4f}")
    
    print("\nOut-of-domain metrics:")
    for k, v in out_domain_metrics.items():
        print(f"{k}: {v:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/predictions_{exp_name}.json", "w") as f:
        json.dump(output_data, f, indent=4)
    
    return all_metrics

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--tokenizer_name_or_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, default=f"{BASE_PATH}/data/finetuning_data/ner/data/Latin_NER_json")
    parser.add_argument("--output_dir", type=str, default=f"{BASE_PATH}/hf_models/finetuned/ner")
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--predict_on", type=str, default="first_tok")

    # segmentation arguments group 
    segmentation_group = parser.add_argument_group("Segmentation")
    segmentation_group.add_argument("--derivations", type=str, default="False")
    segmentation_group.add_argument("--take_first", type=str, default="False")
    segmentation_group.add_argument("--use_predicted_pos", type=str, default="True")
    
    # hyperparam arguments group 
    hyperparam_group = parser.add_argument_group("Hyperparameters")
    hyperparam_group.add_argument("--batch_size", type=int, default=16)
    hyperparam_group.add_argument("--num_epochs", type=int, default=10)
    hyperparam_group.add_argument("--learning_rate", type=float, default=2e-5)
    
    args = parser.parse_args()

    # Define label mappings
    label2id = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
    id2label = {0: 'O', 1: 'B-PERS', 2: 'I-PERS', 3: 'B-LOC', 
                4: 'I-LOC', 5: 'B-GRP', 6: 'I-GRP'}

    
    pretrained_model_name = args.model_name_or_path.split("/")[-1]
    if re.match(r"^.*checkpoint-\d+$", pretrained_model_name):
        pretrained_model_name = args.model_name_or_path.split("/")[-2]
        checkpoint = args.model_name_or_path.split("/")[-1]
        wandb_exp_name = f"{pretrained_model_name}_{checkpoint}_finetune-ner"
    elif "lowercase" in args.output_dir:
        wandb_exp_name = f"{pretrained_model_name}_lowercase_finetune-ner"
    else:
        wandb_exp_name = f"{pretrained_model_name}_finetune-ner"

    wandb_exp_name = f"{wandb_exp_name}_predict-on-{args.predict_on}"
    
    tokenizer_name = args.tokenizer_name_or_path.split("/")[-1]
    

    # load tokenizer
    if args.tokenizer_name_or_path == "bowphs/laberta":
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path, add_prefix_space=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path)
    
    # Load and prepare datasets
    datasets, data_paths = load_and_prepare_datasets(
        args.data_path,
        tokenizer,
        segmented_data='PreTok-MorphSplit' in pretrained_model_name,
        derivations=args.derivations,
        take_first=args.take_first,
        use_predicted_pos=args.use_predicted_pos,
        predict_on=args.predict_on
    )

    # init model 
    # load config 
    config = AutoConfig.from_pretrained(args.model_name_or_path)

    config.num_labels = len(label2id)
    config.id2label = id2label
    config.label2id = label2id

    config.predict_on = args.predict_on
    model = TokenClassificationWithPooling(
        args.model_name_or_path,
        config=config,
        predict_on=args.predict_on,
    )
    '''
    config = AutoConfig.from_pretrained(args.model_name_or_path if not args.test_only else args.output_dir)
    model = BertForTokenClassificationPooling.from_pretrained(
        args.model_name_or_path if not args.test_only else args.output_dir,
        config=config,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        predict_on=args.predict_on
    )   
    
    config = AutoConfig.from_pretrained(args.model_name_or_path)
    config.num_labels = len(label2id)
    config.id2label = id2label
    config.label2id = label2id
    config.predict_on = args.predict_on

    model = TokenClassificationWithPooling.from_pretrained(
        args.model_name_or_path,
        config=config,
        #id2label=id2label,
        #label2id=label2id,
        #predict_on=args.predict_on,
    )
    '''
    # train model
    compute_metrics_fn = get_compute_metrics(id2label, predict_on=args.predict_on)
    if not args.test_only:
        trainer = train_ner_model(
            model, 
            tokenizer, 
            datasets, 
            wandb_exp_name, 
            compute_metrics=compute_metrics_fn,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            predict_on=args.predict_on
        )
    else: 
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            do_train=False,
            do_eval=True,
            per_device_eval_batch_size=args.batch_size,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            compute_metrics=compute_metrics_fn,
            tokenizer=tokenizer,
        )
   
    # evaluate model; save predictions and metrics
    out_dir = f"{BASE_PATH}/results/ner/{args.predict_on}"
    if not os.path.exists(out_dir): os.makedirs(out_dir)

    test_results = evaluate_model(
        trainer, 
        datasets["test"], 
        test_filepath=data_paths["test"], 
        output_dir=f"{BASE_PATH}/results/ner/{args.predict_on}", 
        exp_name=wandb_exp_name, 
        id2label=id2label,
        predict_on=args.predict_on
    )    
    
    with open(f"{out_dir}/{wandb_exp_name}.json", "w") as f:
        json.dump(test_results, f, indent=4)

    # save model
    if not args.test_only:
        model.save_pretrained(args.output_dir)
