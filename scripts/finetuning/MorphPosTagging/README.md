The POS and morphological feature tagging dataset comes from 5 of the [Latin UD treebanks](https://universaldependencies.org/la/index.html).

We use the original UD train/test splits, standardized to use Latin-specific morphological feature labels ([Hudspeth et al., ML4AL 2024](https://aclanthology.org/2024.ml4al-1.21/)).

We provide the morpheme-segmented version of the data here. To get the original version of the data, you will need to download it from the [original repo](https://github.com/slanglab/latin-standardized-treebanks).

Code for training is adapted from this [POS-tagging script](https://github.com/Heidelberg-NLP/ancient-language-models/blob/main/src/ancient-language-models/pos_tagging.py) ([Riemenschneider & Frank, ACL 2023](https://aclanthology.org/2023.acl-long.846/)).

#### References
1. [Exploring Large Language Models for Classical Philology](https://aclanthology.org/2023.acl-long.846/) (Riemenschneider & Frank, ACL 2023)
2. [Latin Morphology through the Centuries: Ensuring Consistency for Better Language Processing](https://aclanthology.org/2023.alp-1.7/) (Gamba & Zeman, ALP 2023)
3. [Latin Treebanks in Review: An Evaluation of Morphological Tagging Across Time](https://aclanthology.org/2024.ml4al-1.21/) (Hudspeth et al., ML4AL 2024)