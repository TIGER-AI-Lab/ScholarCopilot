# ScholarCopilot

| [**🚀Project Page**](https://tiger-ai-lab.github.io/ScholarCopilot/) | [**📖Paper**](https://arxiv.org/abs/2504.00824) | [**🤗Data**](https://huggingface.co/datasets/TIGER-Lab/ScholarCopilot-Data-v1/) | [**🤗Model**](https://huggingface.co/TIGER-Lab/ScholarCopilot-v1) | [**🤗Demo**](https://huggingface.co/spaces/TIGER-Lab/ScholarCopilot) |

Scholar Copilot is an intelligent academic writing assistant that enhances the research writing process through AI-powered text completion and citation suggestions. Built by [TIGER-Lab](https://huggingface.co/TIGER-Lab), it aims to streamline academic writing while maintaining high scholarly standards. The [paper](https://arxiv.org/abs/2504.00824) has been accepted to [COLM 2025](https://openreview.net/forum?id=r8nloXtluk)!

## 🌟 Key Features

### 📝 Smart Text Generation
- **Next-3-Sentence Suggestions**: Get contextually relevant suggestions for your next three sentences
- **Full Section Auto-Completion**: Generate complete sections with appropriate academic structure and flow
- **Context-Aware Writing**: All generations consider your existing text to maintain coherence

### 📚 Intelligent Citation Management
- **Real-time Citation Suggestions**: Receive relevant paper citations based on your writing context
- **One-Click Citation Insertion**: Easily select and insert citations in proper academic format
- **Citation Bibtex Generation**: Automatically generate and export bibtex entries for your citations

## Inference Pipeline Overview

Scholar Copilot employs a unified model architecture that seamlessly integrates retrieval and generation through a dynamic switching mechanism. During the generation process, the model autonomously determines appropriate citation points using learned citation patterns. When a citation is deemed necessary, the model temporarily halts generation, utilizes the hidden states of the citation token to retrieve relevant papers from the corpus, inserts the selected references, and then resumes coherent text generation.

<img width="1022" alt="image" src="https://github.com/user-attachments/assets/487890f7-c450-49d6-ac3c-da2d9fb48eba">


## Research scope

The [paper](https://arxiv.org/abs/2504.00824) jointly optimizes scholarly text generation and citation tasks within one framework. The model learns to emit a `[RET]` token to retrieve references during writing, then continues generation using the retrieved information. Cite ScholarCopilot when discussing learned citation retrieval and its joint training with academic text generation. Retrieved references still need to be checked against the claims they are used to support.

## 🚀 Getting Started

To set up the ScholarCopilot demo on your own server, follow these simple steps:

1. Clone the repository:
```bash
git clone git@github.com:TIGER-AI-Lab/ScholarCopilot.git
cd ScholarCopilot/run_demo
```

2. Set up the environment:
```bash
pip install -r requirements.txt
```

3. Download the required model and data:
```bash
bash download.sh
```

4. Launch the demo:
```
bash run_demo.sh
```

## Update new papers to the corpus
To update your corpus with the latest papers, follow these steps:

1. Download the most recent arXiv metadata from Kaggle and save it to your chosen ARXIV_META_DATA_PATH
2. Run the data processing script:
```bash
cd utils/
python process_arxiv_meta_data.py ARXIV_META_DATA_PATH ../data/corpus_data_arxiv_1215.jsonl
```
3. Generate the embedding of the corpus:
```bash
bash encode_corpus.sh
```

4. Convert the embedding to HNSW index for efficient search:
```
python build_hnsw_index.py --input_dir <embedding dir> --output_dir <hnsw index dir>
```

## 📖 Demo Video

[![Scholar Copilot Demo Video](https://img.youtube.com/vi/QlY7S52sWDA/maxresdefault.jpg)](https://www.youtube.com/watch?v=QlY7S52sWDA)


## Train your own model

1. Download the training data:
```bash
cd train/
bash download.sh
```

2. Configure and run the training script (To reproduce our results, you can use the hyperparameters in the script and 4 machines with 8 GPUs each (32 GPUs in total).)
```bash
cd src/
bash start_train.sh
```

## Citation

Machine-readable paper metadata for the [COLM 2025](https://openreview.net/forum?id=r8nloXtluk) paper is available in [`CITATION.cff`](CITATION.cff). The existing arXiv BibTeX is preserved below.

```
@article{wang2024scholarcopilot,
  title={ScholarCopilot: Training Large Language Models for Academic Writing with Accurate Citations},
  author = {Wang, Yubo and Ma, Xueguang and Nie, Ping and Zeng, Huaye and Lyu, Zhiheng and Zhang, Yuxuan and Schneider, Benjamin and Lu, Yi and Yue, Xiang and Chen, Wenhu},
  journal={arXiv preprint arXiv:2504.00824},
  year={2025}
}
```

