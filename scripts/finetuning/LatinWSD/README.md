The Word Sense Disambiguation dataset was introduced in the paper [Language Pivoting from Parallel Corpora for Word Sense Disambiguation of Historical Languages: A Case Study on Latin](https://aclanthology.org/2024.lrec-main.880/). 

We provide the morpheme-segmented version of the data here. To get the original version of the data, you will need to download it from the [original repo](https://github.com/Ighina/LatinWSD).

```
@inproceedings{ghinassi-etal-2024-language,
    title = "Language Pivoting from Parallel Corpora for Word Sense Disambiguation of Historical Languages: A Case Study on {L}atin",
    author = "Ghinassi, Iacopo  and
      Tedeschi, Simone  and
      Marongiu, Paola  and
      Navigli, Roberto  and
      McGillivray, Barbara",
    editor = "Calzolari, Nicoletta  and
      Kan, Min-Yen  and
      Hoste, Veronique  and
      Lenci, Alessandro  and
      Sakti, Sakriani  and
      Xue, Nianwen",
    booktitle = "Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)",
    month = may,
    year = "2024",
    address = "Torino, Italia",
    publisher = "ELRA and ICCL",
    url = "https://aclanthology.org/2024.lrec-main.880/",
    pages = "10073--10084",
    abstract = "Word Sense Disambiguation (WSD) is an important task in NLP, which serves the purpose of automatically disambiguating a polysemous word with its most likely sense in context. Recent studies have advanced the state of the art in this task, but most of the work has been carried out on contemporary English or other modern languages, leaving challenges posed by low-resource languages and diachronic change open. Although the problem with low-resource languages has recently been mitigated by using existing multilingual resources to propagate otherwise expensive annotations from English to other languages, such techniques have hitherto not been applied to historical languages such as Latin. In this work, we make the following two major contributions. First, we test such a strategy on a historical language and propose a new approach in this framework which makes use of existing bilingual corpora instead of native English datasets. Second, we fine-tune a Latin WSD model on the data produced and achieve state-of-the-art results on a standard benchmark for the task. Finally, we release the dataset generated with our approach, which is the largest dataset for Latin WSD to date. This work opens the door to further research, as our approach can be used for different historical and, generally, under-resourced languages."
}
```