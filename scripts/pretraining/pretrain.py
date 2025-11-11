# adapted from https://medium.com/analytics-vidhya/create-a-tokenizer-and-train-a-huggingface-roberta-model-from-scratch-f3ed1138180c
import os 
from argparse import ArgumentParser
from transformers import (
    RobertaPreLayerNormConfig, 
    RobertaPreLayerNormForMaskedLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_from_disk

import wandb 

import torch
WORLD_SIZE = torch.cuda.device_count()
print(f"Using {WORLD_SIZE} GPUs")

from transformers import TrainerCallback, TrainerControl
import os
import shutil
import re

class RetainCheckpointsCallback(TrainerCallback):
    def __init__(self, output_dir, keep_last_n=2, keep_steps=None):
        self.output_dir = output_dir
        self.keep_last_n = keep_last_n
        self.keep_steps = set(keep_steps) if keep_steps else set()

    def _sorted_checkpoints(self):
        # List all checkpoint folders
        checkpoints = []
        for name in os.listdir(self.output_dir):
            match = re.match(r"checkpoint-(\d+)", name)
            if match:
                step = int(match.group(1))
                path = os.path.join(self.output_dir, name)
                checkpoints.append((step, path))
        # Sort by step number
        return sorted(checkpoints, key=lambda x: x[0])

    def on_step_end(self, args, state, control: TrainerControl, **kwargs):
        step = state.global_step

        if step in self.keep_steps:
            # Force save
            control.should_save = True

        return control

    def on_save(self, args, state, control, **kwargs):
        checkpoints = self._sorted_checkpoints()

        # Determine which to keep
        protected_steps = self.keep_steps.union([s for (s, _) in checkpoints[-self.keep_last_n:]])
        to_delete = [(s, p) for (s, p) in checkpoints if s not in protected_steps]

        for step, path in to_delete:
            print(f"Deleting checkpoint at step {step}: {path}")
            shutil.rmtree(path, ignore_errors=True)

        return control


def load_train_dataset(tokenizer_name, data_path):
    '''train dataset to load depends on the tokenizer name'''
    filepath = os.path.join(data_path, tokenizer_name)
    dataset = load_from_disk(filepath)

    return dataset


if __name__ == "__main__":
    BASE_PATH = '/workspace/latin-bert-morph'

    parser = ArgumentParser()
    parser.add_argument("--tokenizer_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--per_device_batch_size", type=int, default=32)
    parser.add_argument("--total_batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--save_steps", type=int, default=1000)

    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb.init(project="latin-bert-morph-hf", name=args.model_name)

    # load tokenizer and model checkpoint if it exists
    tokenizer_path = f"{BASE_PATH}/tokenizers/{args.tokenizer_name}"
    model_path = f"{BASE_PATH}/hf_models_ssd/{args.model_name}"
    data_path = f"{BASE_PATH}/data_ssd/pretraining_data/tokenized"

    last_checkpoint = get_last_checkpoint(model_path) if os.path.isdir(model_path) else None
    if last_checkpoint:
        print(f"Resuming from checkpoint: {last_checkpoint}")
    else:
        print("No checkpoint found, starting from scratch.")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # load train data, figure out number of samples and steps required
    train_dataset = load_train_dataset(args.tokenizer_name + '_train', data_path)
    val_dataset = load_train_dataset(args.tokenizer_name + '_val', data_path)
    
    num_samples = len(train_dataset) 
    steps_per_epoch = num_samples // args.total_batch_size
    max_steps = steps_per_epoch * args.epochs

    epochs_to_keep = [1, 3, 5, 10, 25, 50]
    steps_to_keep = [steps_per_epoch * e for e in epochs_to_keep]
    print(f'Steps to keep: {steps_to_keep}')

    print(f'Number of samples: {num_samples}')
    print(f'Steps per epoch: {steps_per_epoch}')
    print(f'Max steps: {max_steps} (epochs: {args.epochs})')

    grad_accum_steps = args.total_batch_size // (args.per_device_batch_size * WORLD_SIZE)
    print(f'Gradient accumulation steps: {grad_accum_steps}')

    if args.total_batch_size % (args.per_device_batch_size * WORLD_SIZE) != 0:
        raise ValueError("Total batch size must be divisible by per_device_batch_size × number of GPUs")
    

    if last_checkpoint:
        model = RobertaPreLayerNormForMaskedLM.from_pretrained(last_checkpoint)
    else:
        config = RobertaPreLayerNormConfig(
            vocab_size=len(tokenizer),#tokenizer.vocab_size,
            max_position_embeddings=513, # roberta 1-indexed; bug in HF
            num_attention_heads=12,
            num_hidden_layers=12,
            hidden_size=768,
            type_vocab_size=2,
            pad_token_id=tokenizer.pad_token_id,
            mask_token_id=tokenizer.mask_token_id,
        )
        model = RobertaPreLayerNormForMaskedLM(config=config)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )

    training_args = TrainingArguments(
        output_dir=model_path,
        report_to="wandb",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        evaluation_strategy="steps",
        eval_steps=1000000,
        logging_steps=100,
        learning_rate=args.learning_rate,
        max_steps=max_steps,
        save_total_limit=None,
        fp16=True,
        torch_compile=True,
        torch_compile_mode="default",
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[
            RetainCheckpointsCallback(
                model_path, 
                keep_last_n=2, 
                keep_steps=steps_to_keep
            )
        ]
    )

    print("Tokenizer vocab size:", len(tokenizer))
    print("Model embedding size:", model.get_input_embeddings().num_embeddings)

    print("pad token:", tokenizer.pad_token)
    print("mask token:", tokenizer.mask_token)
    
    trainer.train(resume_from_checkpoint=last_checkpoint)