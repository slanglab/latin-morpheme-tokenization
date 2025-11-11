BASE_PATH = '/work/pi_brenocon_umass_edu/marisa/latin-bert-morph'

VOCAB_SIZE=30000
#TOKENIZER_TYPE='Unigram'
TOKENIZER_TYPE='MorphInitWordPiece'
#TOKENIZER_DATA_NAME='non-ia-subsampled'
TOKENIZER_DATA_NAME='ud-lasla-unsegmented'
SEGMENTED_DATA=False

MORPH_WEIGHT=0.5
SUFFIX_TYPE='lem'
SHRINKING_FACTOR=0.75
DERIVATIONS=False
TAKE_FIRST=True
PRED_POS=True

# ulm variants
#ARGS=f'v-{VOCAB_SIZE}_w-{MORPH_WEIGHT}_{SUFFIX_TYPE}_sf-{SHRINKING_FACTOR}'
#ARGS=f'v-{VOCAB_SIZE}_sf-{SHRINKING_FACTOR}'
#ARGS=f'v-{VOCAB_SIZE}_sf-{SHRINKING_FACTOR}_PreTok-MorphSplit_derivs-{DERIVATIONS}_take-first-{TAKE_FIRST}_pred-pos-{PRED_POS}'

# wordpiece variants 
#ARGS=f'v-{VOCAB_SIZE}_PreTok-MorphSplit_derivs-{DERIVATIONS}_take-first-{TAKE_FIRST}_pred-pos-{PRED_POS}'
#ARGS=f'v-{VOCAB_SIZE}'
ARGS=f'v-{VOCAB_SIZE}_{SUFFIX_TYPE}'

TOKENIZER=f'{BASE_PATH}/tokenizers/{TOKENIZER_TYPE}-tokenizer_train-{TOKENIZER_DATA_NAME}_{ARGS}'

BERT_SIZE='tiny'
#PRETRAINING_DATA='non-ia-segmented'
PRETRAINING_DATA='non-ia-subsampled'
DATA_NAME=f'{TOKENIZER_DATA_NAME}-tok-train_{ARGS}_pretrain-{PRETRAINING_DATA}'
PRETRAINED_MODEL_NAME=f'{BERT_SIZE}-bert_{DATA_NAME}_{TOKENIZER_TYPE}'

WANDB_EXP_NAME=f'{PRETRAINED_MODEL_NAME}_finetune-morph'

output_dir = BASE_PATH + f"/hf_models/finetuned/morph_taggers/{WANDB_EXP_NAME}/"

model_name_or_path = BASE_PATH + f"/hf_models/pretrained/{PRETRAINED_MODEL_NAME}"