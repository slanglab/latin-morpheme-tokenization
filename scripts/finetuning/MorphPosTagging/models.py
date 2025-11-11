import torch
from torch import nn
from transformers import BertPreTrainedModel, BertModel, AutoModel, RobertaModel, RobertaPreLayerNormModel
from transformers import Trainer
from typing import Optional, List
import numpy as np
from torch.utils.data import DataLoader
from transformers import PretrainedConfig

def get_max_words(word_ids: torch.Tensor) -> int:
    """
    Compute the maximum number of *unique* word indices in a batch.

    Args:
        word_ids: torch.Tensor of shape [B, S]
                  with -1 for padding/special tokens.

    Returns:
        int: maximum number of words across the batch.
    """
    B, S = word_ids.shape
    max_words = 0
    for b in range(B):
        wid_list = word_ids[b].tolist()
        # filter out specials/padding
        valid = [wid for wid in wid_list if wid != -1]
        num_words = len(set(valid))
        max_words = max(max_words, num_words)
    return max_words

def collapse_labels(labels, word_ids, max_words=None, pad_value=-100, device=None):
    """
    Collapse token-level labels [B, S] into word-level labels [B, max_words]
    using word_ids [B, S].

    Args:
        labels: torch.Tensor [B, S] — token-level labels (with -100 for ignored tokens).
        word_ids: torch.Tensor [B, S] — word indices for each token, -1 for padding/specials.
        max_words: int, optional — pad all sequences to this number of words.
                   If None, uses max words found in batch.
        pad_value: int — value to use for padding (default: -100).
        device: torch.device — put final tensor on this device.

    Returns:
        torch.Tensor [B, max_words] — word-level labels.
    """
    B, S = labels.shape

    #lengths = []
    #for b in range(B):
    #    wid_list = [wid for wid in word_ids[b].tolist() if wid != -1]
    #    num_words = len(set(wid_list)) if wid_list else 0
    #    lengths.append(num_words)

    if max_words is None:
        #max_words = max(lengths)
        #max_words = (word_ids.max(dim=1).values + 1).max().item()
        #max_words = (word_ids.max(dim=1).values + 1).max().item()
        max_words = get_max_words(word_ids)
        
    collapsed = []
    for b in range(B):
        sent_labels, prev = [], -1
        for wid, l in zip(word_ids[b].tolist(), labels[b].tolist()):
            if wid == -1:
                continue  # skip padding/specials
            if wid != prev:  # first subword of this word
                sent_labels.append(l)
            prev = wid
        
        # Trim in case of over-collection
        if len(sent_labels) > max_words:
            print(f"[collapse_labels] batch {b}: over-collected {len(sent_labels)} vs max_words={max_words}")
            sent_labels = sent_labels[:max_words]
        
        # pad this sentence to max_words
        sent_labels = sent_labels + [pad_value] * (max_words - len(sent_labels))
        collapsed.append(sent_labels)

    #print(f"[collapse_labels] batch {B}: padded {len(collapsed[0])} vs max_words={max_words}")

    return torch.tensor(collapsed, dtype=torch.long, device=device)

class BertForMultiHeadTokenClassification(BertPreTrainedModel):
    def __init__(self, config, num_heads: int, num_labels_per_head: list, predict_on="first_tok"):
        super().__init__(config)
        self.num_heads = num_heads
        self.num_labels_per_head = num_labels_per_head
        self.predict_on = predict_on

        if config.model_type == 'bert':
            self.bert = BertModel(config)
        elif config.model_type == 'roberta':
            self.bert = RobertaModel(config)
        elif config.model_type == 'roberta-prelayernorm':
            self.bert = RobertaPreLayerNormModel(config)
        else:
            raise ValueError(f"Unsupported model type: {config.model_type}")
        
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # Multiple classification heads, one per task
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, num_labels) for num_labels in num_labels_per_head
        ])

        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None, word_ids=None):
        outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        
        if self.predict_on == "mean_pool":
            B, S, H = sequence_output.size()
            device = sequence_output.device

            # Flatten
            flat_output = sequence_output.reshape(-1, H)      # [B*S, H]
            flat_word_ids = word_ids.reshape(-1)              # [B*S]
            flat_batch_ids = torch.arange(B, device=device).repeat_interleave(S)

            # Mask out padding & specials
            mask = flat_word_ids != -1
            flat_output = flat_output[mask]
            flat_word_ids = flat_word_ids[mask]
            flat_batch_ids = flat_batch_ids[mask]

            # Compute max number of words in batch
            #max_words = (word_ids.max(dim=1).values + 1).max().item()
            max_words = get_max_words(word_ids)

            # Build unique (batch, word) index
            indices = flat_batch_ids * max_words + flat_word_ids

            # Sum embeddings and counts per word
            pooled_sum = torch.zeros(B * max_words, H, device=device)
            pooled_sum.index_add_(0, indices, flat_output)

            counts = torch.zeros(B * max_words, device=device)
            counts.index_add_(0, indices, torch.ones_like(flat_word_ids, dtype=torch.float))
            counts = counts.clamp(min=1).unsqueeze(-1)

            # Mean pool
            pooled = pooled_sum / counts
            word_embeddings = pooled.view(B, max_words, H)  # [B, max_words, H]

            # Run classifiers
            logits_per_head = [classifier(word_embeddings) for classifier in self.classifiers]

            loss = None
            if labels is not None:
                # Collapse labels from [B, S] → [B, max_words]
                word_labels = [
                    collapse_labels(lab, word_ids, max_words=max_words, device=device)
                    for lab in labels  # one [B, S] per head
                ]

                # Compute loss head by head
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                losses = [
                    loss_fct(logits.view(-1, num_labels), gold.view(-1))
                    for logits, num_labels, gold in zip(logits_per_head, self.num_labels_per_head, word_labels)
                ]
                loss = sum(losses) / self.num_heads

            return (loss, logits_per_head) if loss is not None else logits_per_head

        else:

            logits_per_head = [classifier(sequence_output) for classifier in self.classifiers]
            
            loss = None
            if labels is not None:
                loss_fct = nn.CrossEntropyLoss()

                #print("=== Model Forward Pass ===")
                #print("Labels type:", type(labels))
                #print("Labels length:", len(labels))
                #print("Logits shapes:", [logits.shape for logits in logits_per_head])
                

                # Compute loss for each head, assuming labels are provided as a list of label sets
                losses = [loss_fct(logits.view(-1, num_labels), labels[i].view(-1)) 
                        for i, (logits, num_labels) in enumerate(zip(logits_per_head, self.num_labels_per_head))]
                loss = sum(losses) / self.num_heads  # Average loss across heads

                #print("Individual losses:", [l.item() for l in losses])
                #print("Final loss shape:", loss.shape)
                #print("Final loss value:", loss.item())
                #print("=== End Forward Pass ===\n")

            return (loss, logits_per_head) if loss is not None else logits_per_head
    
class MultiHeadTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        #print("=== Compute Loss ===")
        #print("Inputs keys:", inputs.keys())
        
        if "labels" not in inputs:
            outputs = model(**inputs)
            final_loss = outputs[0].mean() if isinstance(outputs[0], torch.Tensor) else sum(outputs[0])/len(outputs[0])
            #print("No labels loss shape:", final_loss.shape if hasattr(final_loss, 'shape') else 'scalar')
            #print("=== End Compute Loss ===\n")
            return final_loss
            
        labels = inputs.pop("labels")
        #print("Labels type:", type(labels))
        outputs = model(**inputs, labels=labels)
        
        loss = outputs[0]
        #print("Raw loss type:", type(loss))
        #print("Raw loss shape:", loss.shape if hasattr(loss, 'shape') else 'scalar')
        
        if isinstance(loss, list):
            loss = sum(loss) / len(loss)
        elif isinstance(loss, torch.Tensor) and loss.dim() > 0:
            loss = loss.mean()
            
        #print("Final loss shape:", loss.shape if hasattr(loss, 'shape') else 'scalar')
        #print("=== End Compute Loss ===\n")
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # run default logic
        loss, outputs, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        
        # add word_ids into labels so we can access them later
        if "word_ids" in inputs:
            if isinstance(labels, (list, tuple)):
                labels = (*labels, inputs["word_ids"])
            else:
                labels = (labels, inputs["word_ids"])
        return loss, outputs, labels
    '''
    def evaluation_loop(
        self,
        dataloader,
        description: str,
        prediction_loss_only: Optional[bool] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ):
        print(f"\n=== Starting {description} loop ===")
        
        # Get the evaluation output from parent class
        eval_output = super().evaluation_loop(
            dataloader,
            description,
            prediction_loss_only=False,  # Changed to False to get predictions
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        
        print(f"=== Evaluation output type: {type(eval_output)} ===")
        print(f"=== Has compute_metrics: {self.compute_metrics is not None} ===")
        print(f"=== Has predictions: {eval_output.predictions is not None} ===")
        if eval_output.predictions is not None:
            print(f"=== Predictions type: {type(eval_output.predictions)} ===")
            print(f"=== Predictions shape: {[p.shape for p in eval_output.predictions]} ===")
        
        if self.compute_metrics is not None and not prediction_loss_only:
            # Collect labels from the dataloader
            all_labels = []
            print("=== Collecting labels from dataloader ===")
            for feature in TAGSET.keys():
                feature_labels = []
                for batch in dataloader:
                    print(f"Batch type: {type(batch)}")
                    print(f"Batch keys: {batch.keys() if isinstance(batch, dict) else 'not a dict'}")
                    if isinstance(batch, dict):
                        labels = batch["labels"]
                    else:
                        labels = batch[-1]
                    print(f"Labels type: {type(labels)}")
                    feature_labels.extend([l[feature] for l in labels])
                all_labels.append(np.array(feature_labels))
            
            print(f"=== Collected labels shapes: {[l.shape for l in all_labels]} ===")
            
            # Create metrics input
            metrics_input = (eval_output.predictions, all_labels, eval_output.metrics)
            
            # Compute and update metrics
            metrics = self.compute_metrics(metrics_input)
            eval_output.metrics.update(metrics)
            
        print(f"=== Final metrics: {eval_output.metrics} ===\n")
        
        return eval_output
    
    def get_batch_samples(self, epoch_iterator, num_batches):

        print("=== Get Batch Samples ===")
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches)

        # check if labels are in the batch
        print("Batch samples keys:", batch_samples[0].keys())
        print("=== End Get Batch Samples ===\n")
        return batch_samples, num_items_in_batch
    
    def get_train_dataloader(self) -> DataLoader:
        print("\n=== Creating Train DataLoader ===")
        dataloader = super().get_train_dataloader()
        print("DataLoader collate_fn:", dataloader.collate_fn)
        
        # Check first batch
        
        first_batch = next(iter(dataloader))
        print("First batch type:", type(first_batch))
        print("First batch keys:", first_batch.keys())
        if "labels" in first_batch:
            print("Labels type:", type(first_batch["labels"]))
            print("Labels length:", len(first_batch["labels"]))
        print("=== End Creating Train DataLoader ===\n")
        
        return dataloader
    '''

class BertConfigForMultiHeadTokenClassification(PretrainedConfig):
    def __init__(self, **kwargs):
        # Save and remove label mappings before super init
        id2label = kwargs.pop('id2label', None)
        label2id = kwargs.pop('label2id', None)
        
        # Initialize the parent class without label mappings
        super().__init__(**kwargs)
        
        # Set label mappings after parent init
        if id2label is not None:
            if not isinstance(id2label, dict):
                raise ValueError("Argument id2label should be a dictionary.")
            self.id2label = id2label
            
        if label2id is not None:
            if not isinstance(label2id, dict):
                raise ValueError("Argument label2id should be a dictionary.")
            self.label2id = label2id
