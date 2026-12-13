# Mining Topics and Usage Patterns in Real AI Conversations

**What do people actually ask AI assistants, how do topics change within a conversation, and does usage differ by language?**

This project analyzes real user conversations with ChatGPT from the [WildChat](https://huggingface.co/datasets/allenai/WildChat) dataset. It uses multilingual sentence embeddings and clustering to discover topics at two levels (single messages and whole conversations), then studies how topics follow each other and how usage differs across six languages.

*Final project for CS653 Data Mining, San Diego State University (Fall 2026). Team project by Yohana Núñez Benitez and Elena Lardies. See [My contribution](#my-contribution).*

---

## Key results

| | |
|---|---|
| Conversations analyzed | 50,000 (main sample) + 12,000 (balanced multilingual sample) |
| User messages | 116,842 non-empty messages |
| Message topics found | 8 |
| Conversation clusters found | 15 |
| Adjacent message pairs studied | 66,790 |
| Pairs that keep the same topic | **51.6%** |

**Main findings**
- **People mostly stay on topic.** About half of all consecutive messages keep the same topic. Repeated-topic sequences such as *General knowledge → General knowledge* are the most frequent patterns.
- **The most common topic change is from factual questions to personal, conversational requests.** It appears in 8.5% of the conversations with at least two messages.
- **Conversations are not just collections of single topics.** Some conversation clusters are almost entirely one topic (for example, image-prompt generation is 100% *Prompt engineering* messages), while others, such as programming help or casual chat, mix many topics.
- **Conversation clusters separate the purpose of a request, not only its topic.** Six different conversation clusters share the same dominant message topic (*Writing & text transformation*) but correspond to different tasks, such as IT presentation outlines, role-play replies, scripts and fan fiction.
- **Usage differs clearly by language.** Chinese-labelled conversations are the longest (2.77 user messages on average) and focus on practical requests. German-labelled conversations are mostly a single message (88%) and are dominated by writing and programming requests.

![Message topics across conversation clusters](images/topic_composition_by_cluster.png)

### Message topics

The topics come from unsupervised clustering, so their names are approximate descriptions, not verified labels.

| ID | Topic |
|---|---|
| 0 | Prompt generation and prompt engineering |
| 1 | Writing and text transformation |
| 2 | Creative writing and entertainment |
| 3 | General information and practical requests |
| 4 | General knowledge and factual questions |
| 5 | Personal and conversational requests |
| 6 | Programming and technical computing |
| 7 | Greetings and very short messages |

### How topics change within a conversation

Each row shows where the conversation goes next from a given topic. The strong diagonal shows that users usually stay on the same topic.

![Topic transition proportions](images/topic_transitions.png)

### Topics by conversation language

![Topic distribution by language](images/topics_by_language.png)

---

## Approach

1. **Data preparation.** Loaded 529,428 WildChat conversations, removed 3,215 redacted ones, and built a 50,000-conversation sample stratified by language (seed 42). A separate balanced sample has 2,000 conversations each in English, Chinese, Russian, French, German and Spanish. User messages were extracted while keeping their original position in the conversation.
2. **Message topics.** Embedded 20,000 user messages with the multilingual [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) model (768 dimensions), reduced them with PCA to 50 dimensions, and compared K-Means with K = 5 to 20 using silhouette and Davies-Bouldin scores. Eight topics were kept.
3. **Conversation clusters.** Combined the message embeddings of each conversation into one vector and clustered 49,783 conversations. K = 15 had both the best silhouette (0.113) and the best Davies-Bouldin index (2.634).
4. **Comparing both levels.** Measured how the eight message topics are distributed inside each conversation cluster, using topic purity and entropy.
5. **Topic transitions and sequential patterns.** Applied the topic model to every message, computed transition probabilities between consecutive messages, mined frequent patterns of two and three topics, and compared them with randomly shuffled topic orders.
6. **Language comparison.** Compared topic mix, conversation length and topic-change rates across the six languages, with 95% bootstrap intervals.

**Limitations.** Cluster separation is low (silhouette ≈ 0.11), which is common for real, overlapping user requests, so topic names were checked by reading example messages and are treated as approximate. Language groups come from conversation metadata and do not show a causal effect of language on behaviour.

---

## My contribution

This was a two-person project. My part was the **data preparation and the topic discovery** (notebooks 01–04):

- Built the data pipeline: loading WildChat, removing redacted conversations, stratified and balanced sampling, and extracting user messages while keeping their order.
- Generated the LaBSE embeddings and selected the PCA dimensions and the number of clusters for both the **message topics** and the **conversation clusters**.
- Interpreted and named the topics and clusters by reviewing representative conversations.
- Compared message topics with conversation clusters using purity and entropy.
- Wrote the corresponding report sections.

**Elena Lardies** led the topic-transition analysis, sequential pattern mining and multilingual comparison (notebooks 05–06), and revised the final report. We defined the project, discussed the results and reviewed each other's notebooks together.

---

## Repository structure

```
├── notebooks/
│   ├── 01_Dataset_Preprocessing.ipynb
│   ├── 02_Message_Clustering.ipynb
│   ├── 03_Conversation_Clustering.ipynb
│   ├── 04_Conversation_Message_Comparison.ipynb
│   ├── 05_Topic_Transitions_Sequential_Mining.ipynb
│   └── 06_Language_Usage_Analysis.ipynb
├── docs/
│   ├── Report.pdf                  # Final report
│   └── Presentation.pdf            # Project slides
├── images/                         # Figures used in this README
└── requirements.txt
```

## How to run

The notebooks were built for **Google Colab** and read and write files in `/content/drive/MyDrive/AI_Conversation_Mining`. To use another folder, change `project_path` in notebook 01 and `PROJECT_PATH` in notebooks 02–06.

1. Open the notebooks in Colab and run them in order, 01 to 06. Notebook 01 downloads WildChat from Hugging Face.
2. At the start of each new Colab session, before importing scikit-learn, run:

   ```python
   %pip install -q scikit-learn==1.6.1
   ```

3. A GPU is recommended for notebooks 02, 03 and 06, which generate the embeddings.

The processed datasets, embeddings and fitted models are not included in this repository because of their size and because they contain user messages. They are recreated by running the notebooks. Results may differ slightly from the report because the dataset version and some package versions are not pinned.

## Data and references

- **WildChat:** Zhao et al., *WildChat: 1M ChatGPT Interaction Logs in the Wild*, ICLR 2024. [Hugging Face](https://huggingface.co/datasets/allenai/WildChat)
- **LaBSE:** Feng et al., *Language-agnostic BERT Sentence Embedding*, ACL 2022. [Paper](https://aclanthology.org/2022.acl-long.62/)
- **scikit-learn:** Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 2011.

## Tools

Python · Pandas · NumPy · scikit-learn · Sentence Transformers (LaBSE) · PyTorch · Hugging Face Datasets · SciPy · Matplotlib · Google Colab

---

**Yohana Núñez Benitez** · Data Science & Engineering student
[LinkedIn](https://www.linkedin.com/in/yohana-nunez33) · [GitHub](https://github.com/yohaananb)
