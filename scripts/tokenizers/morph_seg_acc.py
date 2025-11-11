'''
Calculate acontextual morphological alignment of a tokenizer against a gold standard.
'''

from collections import defaultdict
import glob, re
from unidecode import unidecode
from transformers import AutoTokenizer
import pandas as pd
import json
from datetime import datetime
from typing import List
import json

DEBUG = True
PROJ_DIR = 'latin-morpheme-tokenization/'

def get_subwords(word, tokenizer, strip_prefix=''):
    '''
    strip_prefix: a prefix added to subwords that should be removed for comparison of segments.
        For wordpiece, this is '##'. For ULM, this is '▁'. 
    '''
    ids = tokenizer.encode(word, add_special_tokens=False)
    subwords = tokenizer.convert_ids_to_tokens(ids)
    if strip_prefix:
        subwords = [subword.replace(strip_prefix, '') for subword in subwords]

        # remove any empty strings
        subwords = [subword for subword in subwords if subword]
    return subwords


def make_segmentation_dict():
    # load sigmorphon dictionary
    data_dir = PROJ_DIR + 'tokenizer_data/sigmorphon_2022/'
    files = glob.glob(data_dir + '*.tsv')

    word_to_segment = defaultdict(set) # word -> [[seg1, seg2, ...], [seg1, seg2, ...], ...]

    for file in files:
        if file.endswith('test.tsv'):
            continue # only want gold test file
        with open(file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            word, segment = line.strip().split('\t')
            segments = segment.split()
            word = unidecode(word).lower()
            segments = tuple([unidecode(seg).lower() for seg in segments])

            #if len(word_to_segment[word]) > 0 and word_to_segment[word][0] == segments:
            #    continue 
            word_to_segment[word].add(segments)

    # test tokenizers
    tokenizer_dir = PROJ_DIR + 'tokenizers/'
    tokenizer_path= tokenizer_dir + '{}-tokenizer_train-non-ia'

    wp_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path.format('WordPiece'))
    ulm_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path.format('ULM'))


    #word_to_segment['audio']

    #ids = wp_tokenizer.encode('supersederis', add_special_tokens=False)
    #subwords = wp_tokenizer.convert_ids_to_tokens(ids)
    #subwords

    segmentations_dict = {}
    i = 0
    for word, segmentations in word_to_segment.items():
        
        stripped_segments = []
        for segmentation in segmentations:
            stripped_segments.append([seg.replace('@@', '') for seg in segmentation])

        segmentations_dict[i] = {
            'word': word,
            'wordpiece': get_subwords(word, wp_tokenizer, strip_prefix='##'),
            'ulm': get_subwords(word, ulm_tokenizer, strip_prefix='▁'),
            'sigmorphon': stripped_segments
        }

        segmentations_dict[i]['wp_len'] = len(segmentations_dict[i]['wordpiece'])
        segmentations_dict[i]['ulm_len'] = len(segmentations_dict[i]['ulm'])
        segmentations_dict[i]['sigmorphon_len'] = len(segmentations_dict[i]['sigmorphon'][0])


        i += 1


    # save as tsv
    out_file = PROJ_DIR + 'scripts/tokenizers/segmentations.tsv'
    pd.DataFrame.from_dict(segmentations_dict, orient='index').to_csv(out_file, sep='\t', index=False)

def score_single_segmentation(segmentation, gold_segmentation, jv_replace=False):
    '''
    Score a single segmentation against a gold segmentation.
    '''
    if jv_replace:
        for i, seg in enumerate(segmentation):
            for j, char in enumerate(seg):
                if char == 'j':
                    segmentation[i] = seg[:j] + 'i' + seg[j+1:]
                elif char == 'v':
                    segmentation[i] = seg[:j] + 'u' + seg[j+1:]

    correct = 0
    for seg in segmentation:
        if seg in gold_segmentation:
            correct += 1
    return correct

def get_metrics(segmentation_file=PROJ_DIR + 'data/tokenizer_data/eval/acontextual_sigmorphon_test.tsv', 
                gold_name='sigmorphon', 
                tokenizer_paths=[],
                lemlat_seg_file=PROJ_DIR + 'data/tokenizer_data/lemlat_dicts/all-words_derivations=False_take-first=True.json'):
    '''
    Calculate fertility, accuracy, recall, precision, and f1.

    Sigmorphon or lemlat segmentation is the gold standard. Sometimes there are multiple segmentations for a word.
    Use the best scoring segmentation when there are multiple.
    '''
    segmentations = pd.read_csv(segmentation_file, sep='\t')
    #segmentations['wordpiece'] = segmentations['wordpiece'].apply(eval)
    #segmentations['ulm'] = segmentations['ulm'].apply(eval)
    segmentations[gold_name] = segmentations[gold_name].apply(eval)

    jv_replace = gold_name == 'lemlat'

    metrics = {}

    # load lemlat segmentations
    with open(lemlat_seg_file, 'r') as f:
        lemlat_seg_dict = json.load(f)

    for segmentation_type in tokenizer_paths:
        strip_prefix = '##' if 'WordPiece' in segmentation_type else '▁'
        if tokenizer_paths:
            tokenizer = AutoTokenizer.from_pretrained(segmentation_type)
            
            # get base name of tokenizer
            segmentation_type = segmentation_type.split('/')[-1]

        is_segmented = 'PreTok-MorphSplit' in segmentation_type

        if DEBUG: print('  ' + segmentation_type)

        exact_match = 0
        total_words = 0

        subword_match = 0
        total_subwords_gold = 0 # total subwords in gold
        total_subwords_pred = 0

        for i, row in segmentations.iterrows():
            # if no gold segmentation, skip
            if not row['lemlat']: # only going to test on words recognized by lemlat
                continue
            #if DEBUG and i % 50000 == 0:
            #    print(i, end=' ')
            word = row['word']

            #if tokenizer_paths:
            if is_segmented and gold_name == 'sigmorphon':
                input_word = word 
                if word in lemlat_seg_dict:
                    key_ = list(lemlat_seg_dict[word].keys())[0]
                    input_word_list = lemlat_seg_dict[word][key_]
                    input_word = '@'.join(input_word_list)
                segmentation = get_subwords(input_word, tokenizer, strip_prefix=strip_prefix)
            else:
                segmentation = get_subwords(word, tokenizer, strip_prefix=strip_prefix)
            #else:
            #   segmentation = row[segmentation_type]

            total_words += 1

            # if multiple possible gold segmentations, choose the best one
            best_j = 0
            best_score = 0
            for j, gold_segmentation in enumerate(row[gold_name]):
                score = score_single_segmentation(segmentation, gold_segmentation, jv_replace=jv_replace)
                if score > best_score:
                    best_score = score
                    best_j = j
            gold_segmentation = row[gold_name][best_j]

            # count matches to gold
            total_subwords_gold += len(gold_segmentation)
            subword_match += best_score

            if best_score == len(gold_segmentation):
                exact_match += 1

            total_subwords_pred += len(segmentation)

        recall = subword_match / total_subwords_gold
        prec = subword_match / total_subwords_pred
        f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0
        metrics[segmentation_type] = {
            'exact_match': exact_match / total_words,
            'subword_recall': recall,
            'subword_precision': prec,
            'subword_f1': f1,
            'fertility': total_subwords_pred / total_words,
            'gold_fertility': total_subwords_gold / total_words
        }

    return metrics

def compare_segs_update_counts(gold_seg: List[str], pred_seg: List[str], counts: dict):
    n_subwords_match = score_single_segmentation(pred_seg, gold_seg)
    counts['subword_match'] += n_subwords_match

    if n_subwords_match == len(gold_seg):
        counts['exact_match'] += 1

    counts['total_subwords_gold'] += len(gold_seg)
    counts['total_subwords_pred'] += len(pred_seg)

    return counts

def finalize_metrics_dict(counts: dict, total_words: int):
    recall = counts['subword_match'] / counts['total_subwords_gold']
    prec = counts['subword_match'] / counts['total_subwords_pred']
    f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0
    return {
        'exact_match': counts['exact_match'] / total_words,
        'subword_recall': recall,
        'subword_precision': prec,
        'subword_f1': f1,
        'fertility': counts['total_subwords_pred'] / total_words,
        'gold_fertility': counts['total_subwords_gold'] / total_words
    }

def get_metrics_contextual(segmentation_file=PROJ_DIR + 'data/tokenizer_data/eval/in-context_ud_segmentations_unique.csv', tokenizer_paths=[]):
    '''
    Calculate fertility, accuracy, recall, precision, and f1 in-context (with POS info)

    Sigmorphon or lemlatsegmentation is the gold standard. Sometimes there are multiple segmentations for a word.
    Use the best scoring segmentation when there are multiple.
    '''
    segmentations = pd.read_csv(segmentation_file)
    # eval for all columns
    skip_cols = ['Unnamed: 0', 'word', 'lemma', 'pos', 'morph_gold', 'take_first_input', 'no_derivs_input', 'derivs_input']
    for col in segmentations.columns:
        if col in skip_cols:
            continue
        print(col)
        segmentations[col] = segmentations[col].apply(eval)

    # gold segmentations to compare against; 3 ways
    # we can get gold segs from lemlat
    metrics_take_first = {}
    metrics_no_derivs = {}
    metrics_derivs = {}

    for segmentation_type in tokenizer_paths:
        strip_prefix = '##' if 'WordPiece' in segmentation_type else '▁'
        if tokenizer_paths:
            tokenizer = AutoTokenizer.from_pretrained(segmentation_type)
            
            # get base name of tokenizer
            segmentation_type = segmentation_type.split('/')[-1]

        if DEBUG: print('  ' + segmentation_type)

        # what type of pre tokenization?
        if 'PreTok-MorphSplit' in segmentation_type: 
            pre_tok_type_is_morph = True
            # extract "derivation" and "take first" from name 
            # in format "PreTok-MorphSplit_derivs-True_take-first-True"
            match = re.search(r'derivs-(\w+)_take-first-(\w+)_pred-pos-(\w+)', segmentation_type)
            derivations = eval(match.group(1))
            take_first = eval(match.group(2))
        else: 
            pre_tok_type_is_morph = False
            derivations = None
            take_first = None
        
        counts_take_first = {
            'exact_match': 0,
            'subword_match': 0,
            'total_subwords_gold': 0,
            'total_subwords_pred': 0,
        }
        counts_no_derivs = {
            'exact_match': 0,
            'subword_match': 0,
            'total_subwords_gold': 0,
            'total_subwords_pred': 0,
        }
        counts_derivs = {
            'exact_match': 0,
            'subword_match': 0,
            'total_subwords_gold': 0,
            'total_subwords_pred': 0,
        }
        #exact_match = 0
        total_words = 0

        #subword_match = 0
        #total_subwords_gold = 0 
        #total_subwords_pred = 0

        for i, row in segmentations.iterrows():

            #if DEBUG and i % 50000 == 0:
            #    print(i, end=' ')
            
            # figure out what input word to use, depending on pre-tokenization type
            if not pre_tok_type_is_morph:
                word = row['word']
            elif pre_tok_type_is_morph:
                if take_first and not derivations:
                    word = row['take_first_input']
                elif not take_first and not derivations:
                    word = row['no_derivs_input']
                elif not take_first and derivations:
                    word = row['derivs_input']
                # no (take first and derivations) case 
   
            segmentation = get_subwords(word, tokenizer, strip_prefix=strip_prefix)
            total_words += 1

            # test against 3 gold segmentations 
            gold_take_first = row['take_first_seg']
            gold_no_derivs = row['gold_no_derivs_seg']
            gold_derivs = row['gold_with_derivs_seg']

            counts_take_first = compare_segs_update_counts(gold_take_first, segmentation, counts_take_first)
            counts_no_derivs = compare_segs_update_counts(gold_no_derivs, segmentation, counts_no_derivs)
            counts_derivs = compare_segs_update_counts(gold_derivs, segmentation, counts_derivs)

        metrics_take_first[segmentation_type] = finalize_metrics_dict(counts_take_first, total_words)
        metrics_no_derivs[segmentation_type] = finalize_metrics_dict(counts_no_derivs, total_words)
        metrics_derivs[segmentation_type] = finalize_metrics_dict(counts_derivs, total_words)

    metrics = {
        'take_first': metrics_take_first,
        'no_derivs': metrics_no_derivs,
        'derivs': metrics_derivs
    }

    return metrics

def combine_tsv_files(orig_file=PROJ_DIR+'scripts/tokenizers/sample_segmentations.tsv', 
                      add_file=PROJ_DIR+'scripts/tokenizers/lemlat_segmentations_of_sigmorphon_sample.tsv'):
    
    orig_df = pd.read_csv(orig_file, sep='\t')
    add_df = pd.read_csv(add_file, sep='\t', header=None, names=['word', 'lemlat'])

    # lemlat will be missing some words in original; in that case, just add the word with empty list
    def add_seg(row):
        word = row['word']
        if word in add_df['word'].values:
            return eval(add_df.loc[add_df['word'] == word, 'lemlat'].values[0])
        return []
    
    orig_df['lemlat'] = orig_df.apply(add_seg, axis=1)
    

    # save to new file
    out_file = PROJ_DIR + 'scripts/tokenizers/segmentations_add_lemlat.tsv'
    orig_df.reset_index().to_csv(out_file, sep='\t', index=False)

def save_acontextual_results(metrics: dict, gold_name: str):
    date_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    pd.DataFrame.from_dict(metrics, orient='index').to_csv('../../results/tokenizer_eval/{}_acontextual_metrics_{}-gold.csv'.format(date_time, gold_name))

def save_contextual_results(metrics: dict):
    take_first = metrics['take_first']
    no_derivs = metrics['no_derivs']
    derivs = metrics['derivs']

    date_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    pd.DataFrame.from_dict(take_first, orient='index').to_csv('../../results/tokenizer_eval/{}_contextual_metrics_take-first.csv'.format(date_time))
    pd.DataFrame.from_dict(no_derivs, orient='index').to_csv('../../results/tokenizer_eval/{}_contextual_metrics_no-derivs.csv'.format(date_time))
    pd.DataFrame.from_dict(derivs, orient='index').to_csv('../../results/tokenizer_eval/{}_contextual_metrics_derivs.csv'.format(date_time))

if __name__ == '__main__':
    '''
    tokenizer_names = [
        'ULM-tokenizer_train-latincy-unsegmented_v-30000_sf-0.75',
        'ULM-tokenizer_train-latincy-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
        'ULM-tokenizer_train-latincy-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
        #'ULM-tokenizer_train-latincy-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-True_take-first-False_pred-pos-True',
        'WordPiece-tokenizer_train-latincy-unsegmented_v-30000',
        'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
        'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
        #'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-True_take-first-False_pred-pos-True',
        #'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-0.5_sig_sf-0.75',
        'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-0.5_lem_sf-0.75',
        #'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-5.0_sig_sf-0.75',
        #'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-5.0_lem_sf-0.75',
        #'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-50.0_sig_sf-0.75',
        #'MorphWeightedULM-tokenizer_train-latincy-unsegmented_v-30000_w-50.0_lem_sf-0.75',
        #'MorphInitWordPiece-tokenizer_train-latincy-unsegmented_v-30000_sig',
        'MorphInitWordPiece-tokenizer_train-latincy-unsegmented_v-30000_lem',
    ]
    '''
    tokenizer_names = [
        'ULM-tokenizer_train-latincy-sub-05-unsegmented_v-30000_sf-0.75',
        'ULM-tokenizer_train-latincy-sub-05-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
        'ULM-tokenizer_train-latincy-sub-05-segmented_v-30000_sf-0.75_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
        'MorphWeightedULM-tokenizer_train-latincy-sub-05-unsegmented_v-30000_w-0.5_lem_sf-0.75',
        
        'WordPiece-tokenizer_train-latincy-unsegmented_v-30000',
        'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-True_pred-pos-True',
        'WordPiece-tokenizer_train-latincy-segmented_v-30000_PreTok-MorphSplit_derivs-False_take-first-False_pred-pos-True',
        'MorphInitWordPiece-tokenizer_train-latincy-unsegmented_v-30000_lem'
   
    ]
    tokenizer_paths = [PROJ_DIR + 'tokenizers/' + name for name in tokenizer_names]
    wordsplit_tokenizer_paths = [tok_path for tok_path in tokenizer_paths if not 'PreTok-MorphSplit' in tok_path]
    
    
    print('Getting acontextual metrics...')
    print('  using lemlat as gold')
    #lemlat_metrics = get_metrics(gold_name='lemlat', tokenizer_paths=wordsplit_tokenizer_paths)
    #save_acontextual_results(lemlat_metrics, 'lemlat')

    print('  using sigmorphon as gold')
    #sigmorphon_metrics = get_metrics(gold_name='sigmorphon', tokenizer_paths=wordsplit_tokenizer_paths)
    sigmorphon_metrics = get_metrics(gold_name='sigmorphon', tokenizer_paths=tokenizer_paths)
    save_acontextual_results(sigmorphon_metrics, 'sigmorphon')
    

    print('Getting contextual metrics...')
    #contextual_metrics = get_metrics_contextual(tokenizer_paths=tokenizer_paths)
    #save_contextual_results(contextual_metrics)

    #metrics = get_metrics(segmentation_file=PROJ_DIR+'scripts/tokenizers/segmentations_add_lemlat.tsv', gold_name='lemlat')
    #with open(PROJ_DIR + 'scripts/tokenizers/metrics_lemlat-gold.json', 'w') as f:
    #    json.dump(metrics, f, indent=4)

    # convert sigmorphon dict to txt file
    #with open('segmentations.tsv', 'r') as f:
    #    lines = f.readlines()
    #tokens = [line.split('\t')[0] for line in lines]
    #with open('sigmorphon_words.txt', 'w') as f:
    #    f.write('\n'.join(tokens))

    #combine_tsv_files(orig_file=PROJ_DIR+'scripts/tokenizers/segmentations.tsv',
    #                add_file=PROJ_DIR+'scripts/tokenizers/lemlat_segmentations_of_sigmorphon.tsv')