import torch
import torch.nn as nn
from transformers import Trainer, AutoModelForTokenClassification,  AutoConfig
from transformers.modeling_outputs import TokenClassifierOutput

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

class TokenClassificationWithPooling(nn.Module):
    def __init__(self, pretrained_model_name_or_path, config=None, predict_on="first_tok"):
        super().__init__()
        self.model = AutoModelForTokenClassification.from_pretrained(
            pretrained_model_name_or_path,
            config=config,
        )
        self.config = self.model.config
        self.predict_on = predict_on
        self.dropout = getattr(self.model, "dropout", nn.Dropout(self.config.hidden_dropout_prob))
        self.classifier = self.model.classifier  # reuse same classifier
        self.base_model = getattr(self.model, self.model.base_model_prefix)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        word_ids=None,
        **kwargs,
    ):
        # Debug: confirm we're here
        print(f"[DEBUG] Using pooling mode={self.predict_on}")

        # === 1️⃣ First / last token → delegate to original ===
        if self.predict_on in ("first_tok", "last_tok"):
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
                **kwargs,
            )

        # === 2️⃣ Mean-pool path ===
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)

        if word_ids is None:
            raise ValueError("word_ids must be provided for mean-pooling")

        B, S, H = sequence_output.size()
        device = sequence_output.device

        # Flatten
        flat_output = sequence_output.view(-1, H)
        flat_word_ids = word_ids.view(-1)
        flat_batch_ids = torch.arange(B, device=device).repeat_interleave(S)

        mask = flat_word_ids != -1
        flat_output = flat_output[mask]
        flat_word_ids = flat_word_ids[mask]
        flat_batch_ids = flat_batch_ids[mask]

        max_words = int(word_ids.max().item() + 1)
        indices = flat_batch_ids * max_words + flat_word_ids

        pooled_sum = torch.zeros(B * max_words, H, device=device)
        pooled_sum.index_add_(0, indices, flat_output)

        counts = torch.zeros(B * max_words, device=device)
        counts.index_add_(0, indices, torch.ones_like(flat_word_ids, dtype=torch.float))
        counts = counts.clamp(min=1).unsqueeze(-1)

        pooled = pooled_sum / counts
        word_embeddings = pooled.view(B, max_words, H)

        logits = self.classifier(word_embeddings)
        loss = None
        if labels is not None:
            word_labels = collapse_labels(labels, word_ids, max_words, device=device)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.config.num_labels), word_labels.view(-1))

        return TokenClassifierOutput(loss=loss, logits=logits)
    
    def state_dict(self, *args, **kwargs):
        # Only return underlying model weights
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        # Load them back into inner model
        return self.model.load_state_dict(state_dict, *args, **kwargs)

    def save_pretrained(self, save_directory):
        self.model.save_pretrained(save_directory)
        self.config.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, save_directory, **kwargs):
        config = AutoConfig.from_pretrained(save_directory)
        return cls(save_directory, config=config, predict_on=getattr(config, "predict_on", "first_tok"))
    

'''
class TokenClassificationWithPooling(AutoModelForTokenClassification):
    def __init__(self, config):
        super().__init__(config)
        self.predict_on = getattr(config, "predict_on", "first_tok")

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        word_ids=None,
        **kwargs,
    ):
        print("IN FORWARD")
        # CASE 1: "first_tok" or "last_tok"
        if self.predict_on in ["first_tok", "last_tok"]:
            # Use the original forward from HF (computes loss, dropout, classifier)
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
                **kwargs,
            )

        # CASE 2: "mean_pool"
        elif self.predict_on == "mean_pool":
            filter_kwargs = {k: v for k, v in kwargs.items() if k not in ["labels", "word_ids"]}
            # 1️⃣ Run base encoder ONLY (not the classifier)
            base_model = getattr(self, self.base_model_prefix)  # e.g., 'roberta', 'bert'
            outputs = base_model(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                **filter_kwargs,
            )
            sequence_output = outputs[0]  # [B, S, H]

            # 2️⃣ Compute mean-pooled embeddings
            # word_ids: [B, S] with -1 for specials/pad
            B, S, H = sequence_output.size()
            device = sequence_output.device

            flat_output = sequence_output.reshape(-1, H)
            flat_word_ids = word_ids.reshape(-1)
            flat_batch_ids = torch.arange(B, device=device).repeat_interleave(S)

            mask = flat_word_ids != -1
            flat_output = flat_output[mask]
            flat_word_ids = flat_word_ids[mask]
            flat_batch_ids = flat_batch_ids[mask]

            # Compute max number of words per batch
            max_words = int((word_ids.max(dim=1).values + 1).max().item())

            # Sum embeddings per (batch, word)
            indices = flat_batch_ids * max_words + flat_word_ids
            pooled_sum = torch.zeros(B * max_words, H, device=device)
            pooled_sum.index_add_(0, indices, flat_output)

            counts = torch.zeros(B * max_words, device=device)
            counts.index_add_(0, indices, torch.ones_like(flat_word_ids, dtype=torch.float))
            counts = counts.clamp(min=1).unsqueeze(-1)

            pooled = pooled_sum / counts  # mean pool
            word_embeddings = pooled.view(B, max_words, H)

            # 3️⃣ Apply dropout + classifier
            pooled_out = self.dropout(word_embeddings)
            logits = self.classifier(pooled_out)  # [B, W, num_labels]

            loss = None
            if labels is not None:
                # collapse labels to word-level first
                word_labels = collapse_labels(labels, word_ids, max_words=max_words, device=device)
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(logits.view(-1, self.num_labels), word_labels.view(-1))

            return {"loss": loss, "logits": logits}

        else:
            raise ValueError(f"Unsupported predict_on mode: {self.predict_on}")

class BertForTokenClassificationPooling(BertPreTrainedModel):
    def __init__(self, config, num_labels, id2label, label2id, predict_on="first_tok"):
        super().__init__(config)
        self.bert = AutoModel.from_config(config)
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob)
        self.num_labels = num_labels
        self.predict_on = predict_on



    def forward(self, input_ids=None, attention_mask=None, labels=None, word_ids=None, token_type_ids=None, **kwargs):
        outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, **kwargs)
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)

        print("[DEBUG] labels dtype:", labels.dtype)
        print("[DEBUG] labels min/max:", labels.min().item(), labels.max().item())  

        if self.predict_on == "mean_pool":
            B, S, H = sequence_output.size()
            device = sequence_output.device

            # Flatten
            flat_output = sequence_output.reshape(-1, H)      # [B*S, H]
            flat_word_ids = word_ids.reshape(-1)              # [B*S]
            flat_batch_ids = torch.arange(B, device=device).repeat_interleave(S)

            # Mask out padding/specials
            mask = flat_word_ids != -1
            flat_output = flat_output[mask]
            flat_word_ids = flat_word_ids[mask]
            flat_batch_ids = flat_batch_ids[mask]

            max_words = get_max_words(word_ids)

            # Combine batch + word index
            indices = flat_batch_ids * max_words + flat_word_ids

            # Sum and count embeddings per word
            pooled_sum = torch.zeros(B * max_words, H, device=device)
            pooled_sum.index_add_(0, indices, flat_output)

            counts = torch.zeros(B * max_words, device=device)
            counts.index_add_(0, indices, torch.ones_like(flat_word_ids, dtype=torch.float))
            counts = counts.clamp(min=1).unsqueeze(-1)

            # Mean pool
            pooled = pooled_sum / counts
            word_embeddings = pooled.view(B, max_words, H)

            logits = self.classifier(word_embeddings)

            loss = None
            if labels is not None:
                word_labels = collapse_labels(labels, word_ids, max_words=max_words, device=device)
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(logits.view(-1, self.num_labels), word_labels.view(-1))

            return (loss, logits) if loss is not None else logits

        else:
            logits = self.classifier(sequence_output)
            loss = None
            if labels is not None:
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

            return (loss, logits) if loss is not None else logits
'''        
class TrainerWithWordIDs(Trainer):
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # default HF logic returns (loss, logits, labels)
        loss, outputs, labels = super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys
        )

        # Add word_ids so they reach compute_metrics
        if "word_ids" in inputs:
            if isinstance(labels, (list, tuple)):
                labels = (*labels, inputs["word_ids"])
            else:
                labels = (labels, inputs["word_ids"])
        return loss, outputs, labels