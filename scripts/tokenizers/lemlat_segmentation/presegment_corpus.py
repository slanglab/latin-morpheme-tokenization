
import glob, json, os
from natsort import natsorted

PROJ_DIR = 'latin-morpheme-tokenization'

UD_TO_LEMLAT_POS = {
    'NOUN': ['Noun', 'Adjective'],
    'PROPN': ['Noun', 'Adjective'],
    'VERB': ['Verb'],
    'ADJ': ['Adjective', 'Noun'],
    'PRON': ['Pronoun', 'Noun', 'Invariable'], # will be checked in this order, so 'Pronoun' will be checked first
    'ADV': ['Invariable'], #['Adverb', 'Invariable', 'Adjective'],
    'ADP': ['Preposition', 'Invariable'],
    'CCONJ': ['Conjunction', 'Invariable'],
    'SCONJ': ['Conjunction', 'Invariable'],
    'PART': ['Interjection', 'Invariable'],
    'INTJ': ['Interjection', 'Invariable'],
    'DET': ['Pronoun', 'Adjective'],
    'X': ['Invariable', 'Other'],
    'AUX': ['Verb'],
    'PUNCT': [''],
    'NUM': ['Noun', 'Adjective', 'Invariable'],

    #'Locution'
}

SEGMENT_SYMBOL = '@'

DERIVATIONS=False
TAKE_FIRST=True
source = 'latincy'

USE_PREDICTED_POS=True

SAVE_UNSEGMENTED=True

# natsort files 
files = natsorted(glob.glob(f'{PROJ_DIR}/data/tokenizer_data/latincy_conllu/*.conllu'))
print("Files:")
print(files)

def load_segmentation_dict(source='all-words', derivations=DERIVATIONS, take_first=TAKE_FIRST):
    filename = f'parsed_segmentations/{source}_derivations={derivations}_take-first={take_first}.json'

    with open(filename, 'r') as f:
        data = json.load(f)
    print('dict size:', len(data))
    
    # also need to load treebank dict and combine
    if source == 'pretraining':
        with open(f'parsed_segmentations/treebanks_derivations={derivations}_take-first={take_first}.json', 'r') as f:
            treebank_data = json.load(f)
            print('treebank dict size:', len(treebank_data))
        data.update(treebank_data)

    return data

def get_ud_sentences_with_pos(file, ret_all_cols=False):
    # sentences = [[(word, pos),..],..]
    sentences = []
    curr_sentence = []
    with open(file, 'r') as f:
        #i = 0
        for line in f:
            #i += 1
            if line.startswith('#'):
                continue
            elif line.strip() == '':
                sentences.append(curr_sentence)
                curr_sentence = []
            else:
                #print(f'line {i}: {line}')
                columns = line.strip().split('\t')
                if ret_all_cols:
                    curr_sentence.append(columns)
                else:
                    if len(columns) < 4:
                        word = columns[1]
                        pos = 'X'
                    else:
                        word, pos = columns[1], columns[3]
                    curr_sentence.append((word, pos))
    return sentences

def segment_sentence(sentence, segmentation_dict, ret_n_unrecognized=False, ret_all_cols=False):
    '''
    sentence = [(word, pos),..] OR [[id, word, lemma, pos, other, cols.. ],..]
    segmentation_dict = {word: {pos: [segmentation, ..]}}
    ret_n_unrecognized: bool, if True, return number of unrecognized words
    ret_all_cols: bool, if True, return all columns, otherwise return only segmented words; want to be true for pretraining data
        for UD data, so that it can be used for finetuning 

    returns:
        new_sent: [segmented_word, ..] OR [[id, segmented_word, lemma, pos, other, cols.. ],..]
        n_unrecognized: int
    '''
    # check number of columns
    if len(sentence[0]) == 2:
        word_idx = 0
        pos_idx = 1
    else:
        word_idx = 1
        pos_idx = 3

    new_sent = []
    n_unrecognized = 0
    for columns in sentence:
        word = columns[word_idx].lower()
        pos = columns[pos_idx]
        
        if word in segmentation_dict:
            segmentation = []
            if TAKE_FIRST: # ignore pos; should only be 1 segmentation
                print(f"word, pos: {word}, {pos}")
                print("segmentation_dict[word]:", segmentation_dict[word])
                key = list(segmentation_dict[word].keys())[0]
                segmentation = segmentation_dict[word][key]
            
            else:
                lemlat_pos = UD_TO_LEMLAT_POS[pos]
                for lem_pos in lemlat_pos:
                    if lem_pos in segmentation_dict[word]:
                        segmentation = segmentation_dict[word][lem_pos]
                        break
                possible_segs = {tuple(seg) for seg in segmentation_dict[word].values()}
                
                if len(segmentation) == 0 and len(possible_segs) > 1:
                    print(f'({word}, {pos}) not in segmentation_dict: {segmentation_dict[word]}')
                    segmentation = [word]
                elif len(segmentation) == 0 and len(possible_segs) == 1:
                    key = list(segmentation_dict[word].keys())[0]
                    segmentation = segmentation_dict[word][key]
                    print(f'({word}, {pos}) not in segmentation_dict, but only 1 segmentation: {segmentation_dict[word]}')
                #else:
                #    print(f'  word was added: {segmentation}')
            
            segmentation = SEGMENT_SYMBOL.join(segmentation)
            if ret_all_cols:
                columns[word_idx] = segmentation
                new_sent.append(columns)
            else:
                new_sent.append(segmentation)
            
        else:
            if ret_all_cols:
                columns[word_idx] = word
                new_sent.append(columns)
            else:
                new_sent.append(word)
            n_unrecognized += 1
    if ret_n_unrecognized:
        return new_sent, n_unrecognized
    else:
        return new_sent

def save_segmented_sentences(sentences, save_path):
    with open(save_path, 'w') as f:
        for sent in sentences:
            json_obj = {'text': ' '.join(sent)}
            f.write(json.dumps(json_obj) + '\n')


segmentation_dict = load_segmentation_dict(source=source, derivations=DERIVATIONS, take_first=TAKE_FIRST)
save_dir = f'{PROJ_DIR}/data/tokenizer_data/{source}/{source}_segmented_sentences'
save_unsegmented_dir = f'{PROJ_DIR}/data/tokenizer_data/{source}/{source}_unsegmented_sentences'
os.makedirs(save_dir, exist_ok=True)
os.makedirs(save_unsegmented_dir, exist_ok=True)

# for pretraining data (no train test splits)
print('Loading sentences...')
file_to_sentences = {}
n_words = 0
n_sents = 0
for file in files:
    new_sentences = get_ud_sentences_with_pos(file)
    n_words += sum(len(sent) for sent in new_sentences)
    n_sents += len(new_sentences)
    file_to_sentences[file] = new_sentences


print('First sentence:', file_to_sentences[files[0]][0])
print('Number of words:', n_words)
print('Number of sentences:', n_sents)

print('Segmenting sentences...')
n_unrecognized = 0
n_files = len(file_to_sentences)
for f_idx, file in enumerate(file_to_sentences):
    print(f'  Processing file {f_idx} of {n_files}...')
    sentences = file_to_sentences[file]
    segmented_sentences = []
    if SAVE_UNSEGMENTED:
        unsegmented_sentences = []

    for i, sentence in enumerate(sentences):
        new_sent, n_unrecognized_words = segment_sentence(sentence, segmentation_dict, ret_n_unrecognized=True)
        segmented_sentences.append(new_sent)
        n_unrecognized += n_unrecognized_words

        if SAVE_UNSEGMENTED:
            unsegmented_sentences.append([word.replace(SEGMENT_SYMBOL, '') for word in new_sent])

    # save each file
    base_file_name = file.split('/')[-1].split('.')[0]
    idx = base_file_name.split('_')[-1]
    save_path = f'{save_dir}/{source}_derivations={DERIVATIONS}_take-first={TAKE_FIRST}_use-predicted-pos={USE_PREDICTED_POS}_{idx}.jsonl'
    save_segmented_sentences(segmented_sentences, save_path)

    if SAVE_UNSEGMENTED:
        unsegmented_save_path = f'{save_unsegmented_dir}/{source}_{idx}.jsonl'
        save_segmented_sentences(unsegmented_sentences, unsegmented_save_path)

print('Number of unrecognized words:', n_unrecognized)





