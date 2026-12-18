# SEBI Compliance LLM

A small language model adapted to Indian securities and banking regulation. TinyLlama (1.1B parameters) is trained further on SEBI regulations and Basel III standards, then instruction-tuned with QLoRA to answer compliance questions.

> **Status:** the data pipeline and instruction dataset are complete. Training and evaluation results will be added after the GPU run.

## Pipeline

| Stage | What happens |
|---|---|
| 1. Corpus | 49 public PDFs: 43 SEBI regulations and 6 Basel Committee (BIS) standards |
| 2. Cleaning | Removes amendment footnotes (by font size), page labels, running headers, non-English pages and duplicate paragraphs; 8.3M raw characters become 5.8M |
| 3. Packing | TinyLlama tokenizer, BOS/EOS around each document, packed into 2,048-token sequences: 1.43M tokens, 626 train and 72 held-out sequences |
| 4. Continual pre-training | Full fine-tuning of TinyLlama on the packed corpus |
| 5. Evaluation | Held-out perplexity (base vs. adapted) and a check for loss of general knowledge |
| 6. Instruction tuning | QLoRA (4-bit NF4, LoRA r=16 on `q_proj`/`v_proj`) on 2,356 question–answer pairs |

The held-out 10% is whole documents, separated before packing, and never used for training or for the instruction dataset.

## Instruction dataset

[`instruction_dataset.jsonl`](instruction_dataset.jsonl) holds 2,356 pairs (1,884 train, 472 eval) built by rules, without an LLM:

- **Definitions:** `"term" means ...` → *What does "term" mean under the … Regulations?*
- **Titled clauses:** a heading followed by a numbered regulation → *What does regulation N of the … Regulations say about …?*

Every answer is verbatim text from the regulation it cites.

```json
{"instruction": "What does regulation 13 of the SEBI (Intermediaries) Regulations, 2008 say about redressal of investor grievances?",
 "response": "13. (1) The intermediary shall make endeavours to redress investor grievances promptly but not later than forty-five days of receipt thereof ...",
 "source": "sebi_intermediaries_2008", "split": "train"}
```

## Run it

**Google Colab:** File → Open notebook → GitHub → `ganeshkaricharla/sebi-compliance-llm` → `sebi_compliance_llm.ipynb`. Choose a T4 GPU runtime and run the first cell, which clones this repo. Then run the install cell and Run all.

**Elsewhere:** needs an NVIDIA GPU with about 16 GB of memory.

```bash
git clone https://github.com/ganeshkaricharla/sebi-compliance-llm.git
cd sebi-compliance-llm
pip install pymupdf langdetect bitsandbytes transformers==5.27.1 peft==0.22.0 trl==1.20.0 datasets==5.2.0 pandas pyarrow matplotlib requests jupyter
jupyter notebook sebi_compliance_llm.ipynb
```

## Repository

| Path | Contents |
|---|---|
| `sebi_compliance_llm.ipynb` | The full pipeline |
| `corpus_manifest.csv` | Title and source URL of every PDF; the notebook downloads the PDFs from here |
| `domain_corpus/` | Cleaned text, one file per document |
| `instruction_dataset.jsonl` | Question–answer pairs |

## Limitations

- RBI directions are not included because RBI's site blocks scripted downloads; they can be added by hand through `corpus_manifest.csv`.
- Questions follow only two templates, and long clauses are cut at about 170 words.
- This is a research project. Its answers are not legal advice and must be checked against the official regulations.

## Sources

Regulations are public documents from [SEBI](https://www.sebi.gov.in/legal/regulations) and the [Basel Committee on Banking Supervision](https://www.bis.org/bcbs/). Source URLs for each file are in `corpus_manifest.csv`.
