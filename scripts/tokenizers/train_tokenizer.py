import json, glob
from tokenizers import (
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
    Tokenizer,
    Regex,
    AddedToken
)
import cltk
from cltk.sentence.lat import LatinPunktSentenceTokenizer
from transformers import PreTrainedTokenizerFast
from argparse import ArgumentParser
from natsort import natsorted
import os
os.environ["RUST_LOG"] = "debug"

DEBUG=True
DATA_DIR = 'latin-morpheme-tokenization/data/pretraining_data/'
NON_IA_DIR = DATA_DIR + 'deduplicated-non-internet-archive-latin/data/'
LAT_LIT_DIR = DATA_DIR + 'latin-literature-dataset-170M/'

LATINCY_DIR = 'latin-morpheme-tokenization/data/tokenizer_data/latincy/'
UD_DIR = 'latin-morpheme-tokenization/data/tokenizer_data/ud/'
SAVE_DIR = 'latin-morpheme-tokenization/tokenizers/'
UNK_TOK= "[UNK]"
SEGMENT_SYMBOL = '@'


def read_jsonl(file):
    '''
    Read a jsonl file and return a list of strings (text field from each line)
    '''
    with open(file, 'r') as f:
        lines = f.readlines()
    return [json.loads(line)['text'] for line in lines]

def load_weighted_suffixes(file: str, tokenizer_type: str, weight=0.5, strip_prefix=None, continuing_subword_prefix="##"):
    '''
    load newline separated suffix, and return a dict with suffix: weight
    '''
    with open(file, 'r') as f:
        suffixes = f.readlines()

    if tokenizer_type == 'MorphWeightedULM':
        weighted_suffixes = {}
    elif tokenizer_type == 'MorphInitWordPiece':
        weighted_suffixes = []  # list of subwords; not weighted
    
    for suffix in suffixes:
        suffix = suffix.strip()
        if strip_prefix:
            suffix = suffix[len(strip_prefix):]

        if tokenizer_type == 'MorphWeightedULM':
            weighted_suffixes[suffix] = weight
        elif tokenizer_type == 'MorphInitWordPiece':
            weighted_suffixes.append(continuing_subword_prefix + suffix)
    
    return weighted_suffixes

def load_corpus(files: list, split_sentences=True):
    '''
    Read in files, split text into sentences, and return a list of sentences
    '''
    sent_splitter = LatinPunktSentenceTokenizer()

    sents = []
    for file in files:
        if file.endswith('.jsonl'):
            texts = read_jsonl(file)

        for text in texts:
            if split_sentences:
                sents.extend(sent_splitter.tokenize(text))
            else:
                sents.append(text)

    return sents

def corpus_iterator(corpus: list, batch_size=1000):
    '''
    Yield batches of sentences from the corpus
    '''
    for i in range(0, len(corpus), batch_size):
        yield corpus[i:i+batch_size]


def train_tokenizer(save_name: str, 
                    tokenizer_type: str, 
                    vocab_size: int, 
                    files: list, 
                    shrinking_factor: float, 
                    suffix_file: str, 
                    morph_weight: float,
                    pretokenization_type: str,
                    split_sentences: bool):
    '''
    save_name: str, name of directory to save tokenizer
    tokenizer_type: 'ULM', 'WordPiece', 'BPE', or 'MorphWeightedULM'
    files: list of jsonl files to train tokenizer on; each json obj should have a 'text' field
    '''
    # load the corpus and split it into sentences
    if DEBUG: print('Loading corpus...', flush=True)
    #filename = 'train-00000-of-00001-f5342683c254de10.jsonl'
    #files = [DATA_DIR + filename]
    sents = load_corpus(files, split_sentences=split_sentences)

    # pipeline
    if DEBUG: print('Starting tokenizer training...', flush=True)

    # model
    match tokenizer_type:
        case 'ULM':
            model = models.Unigram()
            if pretokenization_type == 'WordSplit':
                pretokenizer = pre_tokenizers.Metaspace()
            elif pretokenization_type == 'MorphSplit':
                pretokenizer = pre_tokenizers.Sequence([
                    pre_tokenizers.Metaspace(),
                    pre_tokenizers.CharDelimiterSplit(delimiter=SEGMENT_SYMBOL)
                ])
            trainer = trainers.UnigramTrainer(
                special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", UNK_TOK],
                unk_token=UNK_TOK,
                vocab_size=vocab_size,
                shrinking_factor=shrinking_factor
            )
            decoder = decoders.Metaspace()
        case 'MorphWeightedULM':
            # load suffixes
            suffixes = load_weighted_suffixes(
                suffix_file, 
                tokenizer_type,
                morph_weight,
                strip_prefix='' if suffix_file.endswith('lemlat_suffixes.txt') else '@@'
            )
            if DEBUG: print(f'Loaded {len(suffixes)} weighted suffixes')

            model = models.Unigram()
            
            if pretokenization_type == 'WordSplit':
                pretokenizer = pre_tokenizers.Metaspace()
            elif pretokenization_type == 'MorphSplit':
                pretokenizer = pre_tokenizers.Sequence([
                    pre_tokenizers.Metaspace(),
                    pre_tokenizers.CharDelimiterSplit(delimiter=SEGMENT_SYMBOL)
                ])
            
            trainer = trainers.MorphWeightedUnigramTrainer(
                special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", UNK_TOK],
                unk_token=UNK_TOK,
                vocab_size=vocab_size,
                shrinking_factor=shrinking_factor,
                upweight_subtokens=suffixes
            )
            decoder = decoders.Metaspace()
        case 'WordPiece':
            model = models.WordPiece()
            if pretokenization_type == 'WordSplit':
                #pretokenizer = pre_tokenizers.BertPreTokenizer()
                pretokenizer = pre_tokenizers.WhitespaceSplit()
            elif pretokenization_type == 'MorphSplit':
                pretokenizer = pre_tokenizers.Sequence([
                    #pre_tokenizers.BertPreTokenizer(),
                    pre_tokenizers.WhitespaceSplit(),
                    pre_tokenizers.Split(
                        pattern=SEGMENT_SYMBOL,  # Split before @, keeping @ with what follows
                        behavior='merged_with_next'  # Since we're using a look-behind, 'isolated' should work
                    )
                    #pre_tokenizers.CharDelimiterSplit(delimiter=SEGMENT_SYMBOL)
                ])
            
            trainer = trainers.WordPieceTrainer(
                vocab_size=vocab_size,
                special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", UNK_TOK],
                morph_delimiter=SEGMENT_SYMBOL if pretokenization_type == 'MorphSplit' else None
            )
            decoder = decoders.WordPiece()
        case 'MorphInitWordPiece':
            model = models.WordPiece()
            pretokenizer = pre_tokenizers.WhitespaceSplit()

            suffixes = load_weighted_suffixes(
                suffix_file, 
                tokenizer_type,
                strip_prefix='' if suffix_file.endswith('lemlat_suffixes.txt') else '@@'
            )
            if DEBUG: print(f'Loaded {len(suffixes)} initial subwords')

            trainer = trainers.WordPieceTrainer(
                vocab_size=vocab_size,
                special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", UNK_TOK],
                initial_subwords=suffixes
            )
            decoder = decoders.WordPiece()
        case 'BPE':
            model = models.BPE()
            pretokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Whitespace(),
                pre_tokenizers.Punctuation()
            ])
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", UNK_TOK]
            )
            decoder = decoders.BPEDecoder()

    tokenizer = Tokenizer(model)

    # normalizers: want to be same regardless of tokenizer type
    tokenizer.normalizer = normalizers.Sequence(
        [
        normalizers.NFD(), 
        normalizers.Lowercase(), 
        normalizers.StripAccents(),
        normalizers.Replace(Regex(" {2,}"), " ") # remove extra spaces
        ]
    )

    # pre-tokenizers and decoders
    #tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    tokenizer.pre_tokenizer = pretokenizer
    tokenizer.decoder = decoder
    
    # train
    tokenizer.train_from_iterator(corpus_iterator(sents), trainer=trainer)
    if DEBUG: print('Finished training tokenizer', flush=True)
   
    # post-processors: BERT style
    cls_token_id = tokenizer.token_to_id("[CLS]")
    sep_token_id = tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"[CLS]:0 $A:0 [SEP]:0",
        pair=f"[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_token_id), ("[SEP]", sep_token_id)],
    )

    # save
    if DEBUG: print('Saving tokenizer to', save_name)
    pretrained_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token=UNK_TOK,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]"
        )
    pretrained_tokenizer.save_pretrained(save_name)
    #tokenizer.save(save_name)   

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--tokenizer_type', type=str, choices=['ULM', 'WordPiece', 'MorphWeightedULM', 'MorphInitWordPiece'])
    parser.add_argument('--train_set', type=str, choices=['non-ia', 'lat-lit', 'ia', 
                                                          'non-ia-subsampled', 'ud-unsegmented', 'ud-segmented', 
                                                          'ud-lasla-unsegmented', 'ud-lasla-segmented',
                                                          'latincy-unsegmented', 'latincy-segmented',
                                                          'latincy-sub-50-unsegmented', 'latincy-sub-50-segmented',
                                                          'latincy-sub-05-unsegmented', 'latincy-sub-05-segmented'])
    parser.add_argument('--vocab_size', type=int, default=30000)
    parser.add_argument('--tokenizer_save_dir', type=str, default=SAVE_DIR)
    parser.add_argument('--run_name', type=str, default=None)

    # note: MorphSplit should only be used with a pre-segmented train set;
    # not used with MorphWeightedULM or MorphInitWordPiece
    parser.add_argument('--pretokenization_type', type=str, choices=['WordSplit', 'MorphSplit'])
    
    # to be used for ULM and MorphWeightedULM
    parser.add_argument('--shrinking_factor', type=float, default=0.75)

    # to be used for MorphWeightedULM only
    parser.add_argument('--morph_weight', type=float, default=None)

    # for MorphWeightedULM and MorphInitWordPiece
    parser.add_argument('--suffix_file', type=str, default=None) 

    # to be used for MorphSplit pretokenization only, for WordPiece and ULM-variants
    parser.add_argument('--use_derivations', action='store_true')
    parser.add_argument('--take_first', action='store_true')
    parser.add_argument('--use_predicted_pos', action='store_true')
    
    args = parser.parse_args()

    train=args.train
    tokenizer_type = args.tokenizer_type 
    train_set = args.train_set # 'non-ia' or 'lat-lit' or 'ia' (or some combo)
    vocab_size = args.vocab_size
    morph_weight = args.morph_weight
    suffix_file = args.suffix_file
    shrinking_factor = args.shrinking_factor
    run_name = args.run_name
    pretokenization_type = args.pretokenization_type
    use_derivations = args.use_derivations
    take_first = args.take_first
    use_predicted_pos = args.use_predicted_pos
    #vocab_size_k = vocab_size // 1000
    
    # save name
    tokenizer_save_dir= SAVE_DIR + f"{tokenizer_type}-tokenizer_train-{train_set}_v-{vocab_size}"
    
    # args related to MorphWeightedULM
    if morph_weight:
        tokenizer_save_dir += f'_w-{morph_weight}'
    
    # args related to suffix file (for MorphWeightedULM and MorphInitWordPiece)
    if suffix_file and suffix_file.endswith('lemlat_suffixes.txt'):
        tokenizer_save_dir += '_lem'
    elif suffix_file and suffix_file.endswith('sigmorphon_suffixes.txt'):
        tokenizer_save_dir += '_sig'
    
    # args related to ULM and MorphWeightedULM
    if shrinking_factor and tokenizer_type in ['ULM', 'MorphWeightedULM']: # only for ULM and MorphWeightedULM
        tokenizer_save_dir += f'_sf-{shrinking_factor}'
    
    # args related to MorphSplit pretokenization
    if pretokenization_type == 'MorphSplit':
        tokenizer_save_dir += f'_PreTok-MorphSplit_derivs-{use_derivations}_take-first-{take_first}_pred-pos-{use_predicted_pos}'
    
    if run_name:
        tokenizer_save_dir += f'_{run_name}'
    
    # get train files
    split_sentences = True
    if train_set == 'lat-lit':
        files = glob.glob(LAT_LIT_DIR + '*.jsonl')
        # don't use any preprocessed files from megatron (they end in 'ss')
        files = [f for f in files if not f.endswith('_ss.jsonl')]
        #print(files)
    elif train_set == 'non-ia':
        files = glob.glob(NON_IA_DIR + '*.jsonl')
        # don't use any preprocessed files from megatron (they end in 'ss')
        files = [f for f in files if not f.endswith('_ss.jsonl')]

        # don't use subsampled files
        files = [f for f in files if 'subsampled' not in f]
        #print(files)
    elif train_set == 'non-ia-subsampled':
        files = glob.glob(NON_IA_DIR + '*.jsonl')
        # don't use any preprocessed files from megatron (they end in 'ss')
        files = [f for f in files if not f.endswith('_ss.jsonl')]

        # use subsampled files
        files = [f for f in files if 'subsampled' in f and not 'langid' in f]
    
    elif train_set == 'ud-unsegmented':
        files = [UD_DIR + 'ud_unsegmented_sentences/train.jsonl']
        split_sentences = False
    elif train_set == 'ud-segmented':
        files = [UD_DIR + f'ud_segmented_sentences/derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_train.jsonl']
        split_sentences = False
    elif train_set == 'ud-lasla-unsegmented':
        files = [UD_DIR + f'ud-lasla_unsegmented_sentences/train.jsonl']
        split_sentences = False
    elif train_set == 'ud-lasla-segmented':
        files = [UD_DIR + f'ud-lasla_segmented_sentences/derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_train.jsonl']
        split_sentences = False

    elif train_set == 'latincy-unsegmented':
        #files = [LATINCY_DIR + 'latincy_unsegmented_sentences/train.jsonl']
        files = natsorted(glob.glob(LATINCY_DIR + 'latincy_unsegmented_sentences/*.jsonl'))
        split_sentences = False
    elif train_set == 'latincy-segmented':
        #files = [LATINCY_DIR + f'latincy_segmented_sentences/derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_train.jsonl']
        files = natsorted(glob.glob(LATINCY_DIR + f'latincy_segmented_sentences/latincy_derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_*.jsonl'))
        split_sentences = False

    elif train_set == 'latincy-sub-50-unsegmented':
        #files = [LATINCY_DIR + 'latincy_unsegmented_sentences/train.jsonl']
        files = natsorted(glob.glob(LATINCY_DIR + 'latincy_unsegmented_sentences/*.jsonl'))
        # take first half of files
        files = files[:len(files)//2]
        split_sentences = False
    elif train_set == 'latincy-sub-50-segmented':
        #files = [LATINCY_DIR + f'latincy_segmented_sentences/derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_train.jsonl']
        files = natsorted(glob.glob(LATINCY_DIR + f'latincy_segmented_sentences/latincy_derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_*.jsonl'))
        split_sentences = False
        # take first half of files
        files = files[:len(files)//2]


    elif train_set == 'latincy-sub-05-unsegmented':
        files = natsorted(glob.glob(LATINCY_DIR + 'latincy_unsegmented_sentences/*.jsonl'))
        # take first 5% of files
        files = files[:len(files)//20]
        split_sentences = False
    elif train_set == 'latincy-sub-05-segmented':
        files = natsorted(glob.glob(LATINCY_DIR + f'latincy_segmented_sentences/latincy_derivations={use_derivations}_take-first={take_first}_use-predicted-pos={use_predicted_pos}_*.jsonl'))
        # take first 5% of files
        files = files[:len(files)//20]
        split_sentences = False
        
        

    
    if train: 
       print('Training tokenizer...', flush=True)
       train_tokenizer(tokenizer_save_dir, tokenizer_type, 
                       vocab_size, files, shrinking_factor, 
                       suffix_file, morph_weight,
                       pretokenization_type, split_sentences
                       )
       
    
    else:
        # load trained tokenizer

        # load pretrained tokenizer
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_save_dir)
       
        # test 
        sent_splitter = LatinPunktSentenceTokenizer()
        text = "Si autem donum universaliter sumatur pro omni eo quod ex Dei munere possidemus, sic caritas simpliciter potissima est, quae nos fini conjungit. [ 1345 ] Super Sent . , lib . 1 d. 17 q. 2 pr . Hic quaeritur , si caritas spiritus sanctus est , cum ipsa augeatur et minuatur in homine , utrum concedendum sit quod spiritus sanctus augeatur vel minuatur in homine . In parte ista Magister objicit contra praedeterminata , et dividitur in partes duas : in prima objicit per rationem ; in secunda per auctoritates , ibi : supra dictum est , quod spiritus sanctus caritas est patris et filii . Prima in tres : primo ponit objectionem ; secundo responsionem , ibi : his itaque respondemus dicentes , quod spiritus sanctus , sive caritas , penitus immutabilis est ; tertio responsionis confirmationem , ibi : ut autem certius fiat quod diximus , auctoritate confirmamus . Objectio autem est duplex , ut patet in littera , et similiter solutio . Supra dictum est , quod spiritus sanctus caritas est patris et filii . Hic objicit per auctoritates , et dividitur in tres partes , secundum tria , quae contra Magistrum ex auctoritatibus eliciuntur . Primum est quod alia est dilectio qua nos diligimus Deum , et Deus diligit nos . Dilectio autem qua Deus diligit nos , est spiritus sanctus . Ergo dilectio qua nos diligimus Deum , est aliud quam spiritus sanctus . Secundum est , quod dicitur caritas esse ex Deo , sicut et fides . Sed fides est ex Deo , ita quod non est Deus . Ergo et caritas ; et hoc ponit ibi : sed aliud est , inquiunt , quod magis urget . Tertium est quod caritas dicitur affectio vel motus mentis . Sed spiritus sanctus non est hujusmodi . Ergo etc . , et hoc ponit ibi : alias quoque inducunt rationes ad idem ostendendum . Quaelibet harum partium dividitur in objectionem et solutionem . Ad intelligentiam hujus partis quinque quaeruntur : 1 utrum caritas augeatur ; 2 de modo augmenti ; 3 utrum quolibet actu augeatur ; 4 utrum sit aliquis terminus augmenti ; 5 utrum diminuatur . [ 1347 ] Super Sent . , lib . 1 d. 17 q. 2 a. 1 arg . 1 Ad primum sic proceditur . Videtur quod caritas non augeatur . Nihil enim augetur nisi quantum . Sed nullum simplex est quantum , quia omne quantum est divisibile . Caritas autem est simplex habitus , et ita non est quantum per se , nec similiter per accidens , cum ejus subjectum , scilicet anima , sit etiam indivisibile . Ergo non augetur . "
        sents = sent_splitter.tokenize(text)

        for i in range(len(sents)-1):
            sent1 = sents[i]
            sent2 = sents[i+1]

            print(f'Sent1: {sent1}')
            print(f'Sent2: {sent2}')

            encoding = tokenizer.encode(sent1, sent2)
            print('Encoding:')
            print(encoding)

            print('ids to tokens:')
            toks = tokenizer.convert_ids_to_tokens(encoding)
            print(toks)

            print('Decoding:')
            print(tokenizer.decode(encoding))
            print('------------------------')

        

    