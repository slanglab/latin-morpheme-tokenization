import re, itertools, glob, json

POS_TYPES = [ # lemlat POS types
    'Noun',
    'Verb',
    'Adjective',
    'Pronominal',
    'Pronoun',
    'Adverb',
    'Preposition',
    'Conjunction',
    'Interjection',
    'Abbreviation',
    'Invariable',
    'Other',
    'Locution'
]

DERIVATIONS=False
TAKE_FIRST=True
#source = 'treebanks'
#source = 'pretraining'
source = 'latincy'

if source == 'treebanks':
    files = glob.glob('lemlat_output/lemlat_segs_treebanks/treebank_words_*.txt')
elif source == 'pretraining':
    files = glob.glob('lemlat_output/lemlat_segs_pretraining/pretraining_words_*.txt')
elif source == 'latincy':
    files = glob.glob('lemlat_output/lemlat_segs_latincy/latincy_words_*.txt')


def reverse_jv_replace_seg(word, segmentation):
    '''
    word: str, should have j and/or v
    segmentation: list[str], len of all strs should == len(word);
        should have i and/or u only, output from lemlat
    '''
    i = 0 # char index into word
    new_segmentation = []
    #print(word)
    #print(segmentation)
    for segment in segmentation:
        list_seg = list(segment)
        for j, char in enumerate(list_seg):
            #print(char, end=' ')
            if char == 'i' and word[i] == 'j':
                list_seg[j] = 'j'
                #print('REPLACED', end=' ')
            elif char == 'u' and word[i] == 'v':
                list_seg[j] = 'v'
                #print('REPLACED', end=' ')
            i += 1
        new_seg = ''.join(list_seg)
        new_segmentation.append(new_seg)
    #print('  new_segmentation', new_segmentation)
    return new_segmentation


def optional_affix(word, segmentation, affix, affix_type):
    '''
    Determines which characters of an affix with optional parts (in parentheses) 
    actually appear in the word.
    
    Args:
        word (str): The complete word
        segmentation (list): List of morphemes
        affix (str): The affix pattern with optional parts in parentheses
        affix_type (str): Type of affix ('Derivation_Prefix' or 'Derivation_Suffix')
    
    Returns:
        str: The actual affix form found in the word
    '''
    # special_case: 'in' will have the meaning in parentheses,
    # but we want to return 'in'
    # for example: "in (negation)" -> "in"
    if re.match(r'in\s*\(', affix) and affix_type == 'Derivation_Prefix':
        return 'in'
    
    # Find the relevant morpheme based on affix type
    #if affix_type == 'Derivation_Suffix':
    #    # Look for morpheme ending with the non-optional part of affix
    #    base_affix = re.sub(r'\([^)]*\)', '', affix)  # Remove optional parts
    #    print('base_affix', base_affix)
    #    for morpheme in segmentation:
    #        if morpheme.endswith(base_affix):
    #            check_word = morpheme
    #            break
    #    else:
    #        return None
    #else:  # Prefix
    #    check_word = segmentation[0]  # Prefix should be in first morpheme
    check_word = segmentation[0]
    #print('check_word', check_word)
    # Find all patterns within parentheses and their positions
    optional_parts = [(m.group(1), m.start()) for m in re.finditer(r'\((.*?)\)', affix)]
    #print('optional_parts', optional_parts)
    
    # Start with the full affix, remove parentheses and take first option for each choice
    #actual_affix = affix
    #for opt_str, _ in optional_parts:
        # If it's a single character, replace with empty string first
    #    if '/' not in opt_str:
    #        actual_affix = actual_affix.replace(f'({opt_str})', '')
    #    else:
    #        # For multiple options, start with empty string as an option
    #        actual_affix = actual_affix.replace(f'({opt_str})', '')
    #print('actual_affix', actual_affix)
    # Create list of all options for each optional part
    all_options = []
    for opt_str, _ in optional_parts:
        if '/' in opt_str:
            all_options.append([''] + opt_str.split('/'))
        else:
            all_options.append(['', opt_str])
    #print('all_options', all_options)
    # Get the base pattern with placeholders for optional parts
    base_pattern = re.sub(r'\([^)]*\)', '{}', affix)
    
    # For each optional part
    best_match = ''
    for combination in itertools.product(*all_options):
        test_affix = base_pattern.format(*combination)
        
        if affix_type == 'Derivation_Suffix':
            if check_word.endswith(test_affix) and len(test_affix) > len(best_match):
                best_match = test_affix
        else:  # Prefix
            if check_word.startswith(test_affix) and len(test_affix) > len(best_match):
                best_match = test_affix       
    
    return best_match if best_match else None


def segment_with_affix(word, segmentation, affix, affix_type):
    '''
    affix could appear anywhere, so find where it is 
    and segment there
    '''
    # denotes optional characters; 
    if '(' in affix:
        affix = optional_affix(word, segmentation, affix, affix_type)
        if affix is None:
            #print('warning: affix not found')
            return segmentation

    new_segmentation = []
    for i, seg in enumerate(segmentation):
        if affix_type == 'Derivation_Prefix' and seg.startswith(affix):
            new_segmentation.append(affix)
            new_segmentation.append(seg[len(affix):])
        elif affix_type == 'Derivation_Suffix' and seg.endswith(affix):
            new_segmentation.append(seg[:-len(affix)])
            new_segmentation.append(affix)
        else:
            new_segmentation.append(seg)
    return new_segmentation


def add_to_curr_analysis(analyses, jv_analyses, curr_word, curr_pos, curr_seg, curr_affix, curr_enclitica, has_jv, word_jv):
    
    if curr_pos not in POS_TYPES:
        #print(f'warning: {curr_pos} not in POS_TYPES')
        curr_pos, curr_seg, curr_enclitica, curr_affix = '', [], '', ''  
        return analyses, jv_analyses, curr_pos, curr_seg, curr_enclitica, curr_affix
    
    if TAKE_FIRST:
    
        if curr_pos and len(analyses) == 0:
            analyses[curr_pos] = curr_seg
            if has_jv:
                jv_seg = reverse_jv_replace_seg(word_jv, curr_seg)
                jv_analyses[curr_pos] = jv_seg

        curr_pos, curr_seg, curr_enclitica, curr_affix = '', [], '', ''  
        return analyses, jv_analyses, curr_pos, curr_seg, curr_enclitica, curr_affix
    
    # if Not taking first analysis given, decide which to take:
    # 1. if no analysis already for this POS, take it
    if curr_pos and (not curr_pos in analyses or curr_affix != ''):
        analyses[curr_pos] = curr_seg
        print(f'  - analyses[curr_pos]: {curr_seg}')
        if has_jv:
            jv_seg = reverse_jv_replace_seg(word_jv, curr_seg)
            jv_analyses[curr_pos] = jv_seg
            print(f'  - jv_analyses[curr_pos]: {jv_seg}')

    # 2. analysis exists for this POS but it's different from what we have
    elif curr_pos in analyses and curr_seg != analyses[curr_pos]:
        print(f'{curr_word} has multiple analyses for {curr_pos}')
        print(f'  - prev: {analyses[curr_pos]}')
        print(f'  - curr: {curr_seg}')
        alt_seg = analyses[curr_pos]
        if has_jv:
            jv_alt_seg = jv_analyses[curr_pos]
            print(f'  - jv alt seg: {jv_alt_seg}')

        # if one seg has only 1 morpheme, choose the other (longer)
        if len(curr_seg) > 1 and len(alt_seg) == 1:
            analyses[curr_pos] = curr_seg
            print('  - Choosing non-single-segment analysis')
        elif len(curr_seg) == 1 and len(alt_seg) > 1:
            analyses[curr_pos] = alt_seg
            if has_jv:
                jv_analyses[curr_pos] = jv_alt_seg
            print('  - Choosing non-single-segment analysis')
        
        # if same # of segments, choose one with longer suffix
        elif len(curr_seg) == len(alt_seg):
            if len(curr_seg[-1]) > len(alt_seg[-1]):
                analyses[curr_pos] = curr_seg
            elif len(curr_seg[-1]) < len(alt_seg[-1]):
                analyses[curr_pos] = alt_seg
                if has_jv:
                    jv_analyses[curr_pos] = jv_alt_seg

            print('  - Same # of segments, choosing longer suffix')

        # if suffixes are same length AND diff # of segments, 
        # choose longer segmentation
        elif len(curr_seg[-1]) == len(alt_seg[-1]):
            if len(curr_seg) > len(alt_seg):
                analyses[curr_pos] = curr_seg
            print('  - Same suffix length, choosing longer segmentation')

        # if suffixes are different AND diff # of segments, 
        # choose longer segmentation
        else:
            if len(curr_seg) > len(alt_seg):
                analyses[curr_pos] = curr_seg
            print('  - Suffixes different, choosing longer segmentation')

    # reset for next analysis
    curr_pos = ''
    curr_seg = []
    curr_enclitica = ''
    curr_affix = ''

    return analyses, jv_analyses, curr_pos, curr_seg, curr_enclitica, curr_affix


def parse_txt_output(file):
    with open(file, 'r') as f:
        lines = f.readlines()

    # map word -> {POS: segmentation}
    all_words = {}

    curr_word = ''
    has_jv = False
    analyses = {} # for curr word, {POS: segmentation}
    jv_analyses = {} # for curr word, {POS: segmentation}
    curr_pos = ''
    curr_seg = []
    curr_enclitica = ''
    curr_affix = ''
    for i, line in enumerate(lines):
        
        if line.startswith('Analysed wordform : '):
            
            # add prev word to all_words if it exists
            if curr_word:
                (analyses, 
                 jv_analyses, 
                 curr_pos, 
                 curr_seg, 
                 curr_enclitica, 
                 curr_affix) = add_to_curr_analysis(analyses, jv_analyses, curr_word, curr_pos, curr_seg, curr_affix, curr_enclitica, has_jv, word_jv)

                if analyses:  
                    print(f'Adding to all_words: all_words[{curr_word}] = {analyses}')                  
                    all_words[curr_word] = analyses
                    if has_jv: 
                        print(f'Adding to all_words: all_words[{word_jv}] = {jv_analyses}')
                        all_words[word_jv] = jv_analyses

               # reset for next word
                analyses, jv_analyses = {}, {}
                curr_word, curr_pos, curr_enclitica, curr_affix = '', '', '', ''
                curr_seg = []
            
            curr_word = line.split()[-1].strip()
            print('set curr_word', curr_word)

            # make sure an analysis exists
            analysis_line = lines[i+2] if i+2 < len(lines) else ''
            if 'ANALYSIS' not in analysis_line:
                print('no analysis found, skipping')
                analyses, jv_analyses = {}, {}
                curr_word, curr_pos, curr_enclitica, curr_affix = '', '', '', ''
                curr_seg = []
                continue

            # input may have j and v, but analysis will not
            # want to have both versions
            word_jv = lines[i-1].split()[-1].strip()
            has_jv = word_jv != curr_word

        elif 'ANALYSIS' in line:
            print('New analysis found')
            # starting new analysis, so
            # add curr analysis to analyses if it exists
            (analyses, 
            jv_analyses, 
            curr_pos, 
            curr_seg, 
            curr_enclitica, 
            curr_affix) = add_to_curr_analysis(analyses, jv_analyses, curr_word, curr_pos, curr_seg, curr_affix, curr_enclitica, has_jv, word_jv)
                  

        elif line.startswith('enclitica : '):
            curr_enclitica = line.split()[-1].strip()

        elif line.startswith('SEGMENTATION:'):
            #print('line:', line)
            if '\t' in line:
                _, curr_seg = line.split('\t')
                curr_seg = curr_seg.strip().split()
            else:
                curr_seg = line.split('SEGMENTATION:')[1].strip().split()
            print('curr_seg, type:', curr_seg, type(curr_seg))

            # strip out '-' from suffixes
            curr_seg = [seg.replace('-', '') for seg in curr_seg]

            # remove any * in segments
            curr_seg = [seg.replace('*', '') for seg in curr_seg]
            # if enclitica exists, add it to the end of the segmentation
            if curr_enclitica:
                curr_seg.append(curr_enclitica)

        elif line.startswith('\tPoS:'):
            curr_pos = line.split()[-1].strip()

        elif DERIVATIONS and line.startswith('\tAffix: '):
            curr_affix = line.split()
            curr_affix = curr_affix[1] # ["Affix:", "affix", "(info)"] -> "affix"
            #print('Affix line:', line)
            #print('lines i-2:', lines[i-2])
            type_line = lines[i-2]
            if type_line == '\n':
                type_line = lines[i-3]
            affix_type = type_line.split()[-1].strip()
            if affix_type not in ['Derivation_Prefix', 'Derivation_Suffix']:
                # we will skip this, because we couldn't find the affix type
                continue

            # curr seg should be defined already
            curr_seg = segment_with_affix(curr_word, curr_seg, curr_affix, affix_type)

    # add last analysis 
    (analyses, 
        jv_analyses, 
        curr_pos, 
        curr_seg, 
        curr_enclitica, 
        curr_affix) = add_to_curr_analysis(analyses, jv_analyses, curr_word, curr_pos, curr_seg, curr_affix, curr_enclitica, has_jv, word_jv)
    
    if curr_word and curr_word not in all_words and analyses:
        all_words[curr_word] = analyses
        if has_jv: all_words[word_jv] = jv_analyses

    return all_words

res = {}
N = len(files)
for i, file in enumerate(files):
    print(f'Processing {i+1} of {N}: {file}')
    file_res = parse_txt_output(file)
    res.update(file_res)


print(f'Total number of words: {len(res)}')

save_name = f'parsed_segmentations/{source}_derivations={DERIVATIONS}_take-first={TAKE_FIRST}.json'
with open(save_name, 'w') as f:
    json.dump(res, f, indent=4)
print(f'Saved to {save_name}')