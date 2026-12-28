# PriceLens — Autonomous Agentic Deal Discovery System

An end-to-end AI engineering project exploring traditional machine learning, deep learning, frontier large language models, parameter-efficient fine-tuning, Retrieval-Augmented Generation (RAG), ensemble modelling and autonomous agentic systems for product price estimation and online deal discovery.

PriceLens autonomously discovers online deals, estimates product values using a hybrid AI architecture, identifies potentially undervalued products and surfaces opportunities through an interactive dashboard and push notifications.

The system combines a custom QLoRA fine-tuned Llama 3.2 3B model deployed on Modal with a frontier LLM enhanced by semantic retrieval.

**[Live Application](https://ranugaolitha1210--pricelens-web-web.us-east.modal.run)** · [Model Evaluation](#12-consolidated-model-evaluation) · [Architecture](#13-autonomous-agentic-system) · [Getting Started](#getting-started)

> The public demonstration executes the full agentic workflow on demand. Automatic periodic scanning and personal push notifications are disabled in public mode. The first page load may take longer due to a cloud container cold start.

![PriceLens dashboard showing discovered deals and estimated savings](assets/dashboard_overview.png)

*PriceLens dashboard displaying product descriptions, advertised prices, estimated values and potential savings.*

---

## About this portfolio edition

This repository is a clean source-code snapshot of PriceLens. The original working repository, processed datasets, trained adapter and populated ChromaDB are maintained separately. Notebook execution outputs have been cleared to avoid redistributing source-derived product records; the recorded aggregate evaluation results and dashboard screenshots are retained. The deployed application linked above uses the original private artifacts. To run or reproduce the workflow locally, supply appropriately authorized datasets, a compatible trained adapter and a populated product vector store; the public repository is not a self-contained inference distribution.

## Key Achievements

| Achievement | Result |
|---|---:|
| Filtered product metadata records | 2,933,577 |
| Records after deduplication | 2,887,890 |
| Weighted sampling pool | 820,000 |
| Final processed dataset | 22,000 products |
| Product categories | 8 |
| Missing product summaries | 0 |
| Main model configurations benchmarked | 12 |
| QLoRA fine-tuning improvement over base Llama | 36.97% reduction in MAE |
| Products indexed in the vector database | 20,000 |
| Best recorded Mean Absolute Error | $39.58 |
| Final deployment | Modal CPU and GPU services |

![Comparison of mean absolute price prediction errors across twelve model configurations](assets/model_evaluation.png)

*Comparative price prediction benchmark across traditional ML, deep learning, frontier LLMs, base and fine-tuned Llama, RAG and ensemble modelling. Mean Absolute Error (MAE) is measured in USD; lower is better.*

---

## Project Overview

Determining whether an advertised product represents a worthwhile deal requires an understanding of its specifications, brand, category, condition and expected market value.

PriceLens investigates multiple computational approaches to this problem, progressing from conventional regression models to fine-tuned large language models and retrieval-enhanced inference. The resulting system integrates the selected models into an autonomous, tool-calling agentic workflow capable of discovering and evaluating online deals with minimal human intervention.

### Project Objectives

- Investigate different machine learning and LLM architectures for product price estimation.
- Construct a structured product dataset from large-scale product metadata.
- Fine-tune an open-weight language model using QLoRA.
- Enhance price estimation through semantic retrieval of comparable products.
- Experiment with weighted ensembles combining specialist and frontier models.
- Integrate the selected approach into an autonomous agentic application.
- Deploy the application and specialist inference service to the cloud.

## End-to-End AI Engineering Pipeline

```mermaid
flowchart TD
    A[Amazon Reviews 2023 Metadata] --> B[Data Curation and Filtering]
    B --> C[Deduplication and Weighted Sampling]
    C --> D[LLM-Based Data Preprocessing]
    D --> E[Dataset and Prompt Preparation]
    E --> F[Traditional ML Evaluation]
    E --> G[Deep Learning Evaluation]
    E --> H[Frontier LLM Evaluation]
    E --> I[Base Llama Evaluation]
    E --> J[QLoRA Fine-Tuning]
    J --> K[Fine-Tuned Model Evaluation]
    E --> L[Training Set Embeddings and Vector Database]
    L --> M[RAG-Based Price Estimation]
    F --> N[Comparative Model Evaluation]
    G --> N
    H --> N
    I --> N
    K --> N
    M --> N
    K --> O[Weighted Ensemble]
    M --> O
    N --> O
    O --> P[Autonomous Agentic System]
    P --> Q[Cloud Deployment and Dashboard]
```

---

## 1. Data Curation

The dataset was constructed using product metadata from the [Amazon Reviews 2023 dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), published by McAuley Lab.

### Product Categories

- Appliances
- Automotive
- Cell Phones and Accessories
- Electronics
- Musical Instruments
- Office Products
- Tools and Home Improvement
- Toys and Games

### Curation Process

A data processing pipeline extracts and normalizes product information, including titles, descriptions, features, specifications, weights and prices.

- Parallel data processing using Python's `ProcessPoolExecutor`.
- Product price filtering between $0.50 and $999.49.
- Minimum cleaned description length of 600 characters.
- Text normalization and removal of selected irrelevant metadata.
- Product weight normalization.
- Deduplication based on product titles and complete descriptions.
- Exploratory analysis of price distributions, category distributions and product characteristics.
- Price-weighted sampling and category-specific downweighting to reduce imbalance and improve representation of higher-priced products.

### Dataset Reduction

| Stage | Number of products |
|---|---:|
| Filtered product records | 2,933,577 |
| After deduplication | 2,887,890 |
| Weighted sampling pool | 820,000 |
| Selected experimental dataset | 22,000 |

The resulting experimental dataset balances computational requirements with sufficient data for model training and evaluation.

**Implementation:** [Data Curation Notebook](data_curation/curate.ipynb)

Supporting components: [Item Loader](accessories/loader.py), [Data Parser](accessories/parser.py), [Item Model](accessories/items.py).

## 2. Data Preprocessing

Raw product descriptions frequently contain inconsistent formatting, lengthy specifications and unnecessary information. An LLM-powered preprocessing pipeline transforms product metadata into concise, standardized descriptions:

```text
Title: Rewritten product title
Category: Product category
Brand: Product brand
Description: Concise product description
Details: Relevant features and specifications
```

### Preprocessing Approaches

Initial preprocessing experiments explored GPT-OSS-20B through Groq, Llama 3.2 through Ollama and GPT-6 Luna through the OpenAI API. The final experimental dataset was processed using GPT-6 Luna through the OpenAI Batch API.

### Batch Processing and Recovery

The preprocessing pipeline incorporates JSONL request generation, batch submission, result retrieval and product-level reconciliation using unique identifiers.

During preprocessing, one batch expired before all requests completed. Successful responses were recovered from the expired batch, and the remaining missing product was individually reprocessed rather than resubmitting the entire batch.

**Final result: 22,000 processed products with zero missing summaries.** Completeness of summaries does not by itself establish their factual accuracy.

**Implementation:** [Data Preprocessing Notebook](preprocessing/preprocessing.ipynb)

Supporting component: [Batch Processing Utility](accessories/batch.py).

## 3. Dataset Preparation and Prompt Engineering

The experimental dataset was partitioned into separate training, validation and testing sets.

| Dataset split | Products |
|---|---:|
| Training | 20,000 |
| Validation | 1,000 |
| Testing | 1,000 |
| **Total** | **22,000** |

For language model fine-tuning, product descriptions were transformed into prompt-completion pairs using the Llama tokenizer.

Example prompt:

```text
What does this cost to the nearest dollar?

Title: Example Wireless Headphones
Category: Electronics
Brand: Example Brand
Description: Wireless over-ear headphones with noise cancellation.
Details: Bluetooth connectivity and rechargeable battery.

Price is $
```

The corresponding training completion contains the target price.

Additional preparation included token-length distribution analysis, a 110-token product summary cutoff, separate prompt and completion fields, rounded training and validation price targets and preservation of original price values for testing.

Only 55 product summaries (approximately 0.2% of the dataset) required truncation at the selected cutoff.

**Implementation:** [Final Dataset Preparation Notebook](final_dataset/preparation.ipynb)

## 4. Traditional Machine Learning Evaluation

Several traditional machine learning approaches were implemented and evaluated to establish baseline performance before introducing large language models.

| Model | Approach |
|---|---|
| Linear Regression | Numerical features: weight, missing weight indicator and description length |
| Linear Regression with NLP | Bag-of-words text representation using CountVectorizer |
| Random Forest | Ensemble of decision trees using text-derived features |
| XGBoost | Gradient-boosted regression trees using text-derived features |

The NLP-based regression experiments used product descriptions represented through a bag-of-words model with up to 2,000 features. The Random Forest model used 15,000 training examples and 100 estimators; XGBoost used 1,000 estimators.

### Results

| Model | MAE (USD) | MSE | R² |
|---|---:|---:|---:|
| Linear Regression | $99.29 | 19,304 | 0.036 |
| Linear Regression with NLP | $80.87 | 13,827 | 0.310 |
| Random Forest | $70.00 | 13,426 | 0.330 |
| XGBoost | **$68.32** | 11,339 | 0.434 |

XGBoost achieved the lowest MAE among the traditional machine learning configurations evaluated.

**Implementations:** [Linear Regression](ML_model_evaluation/Linear_Regression.ipynb) · [Linear Regression with NLP](ML_model_evaluation/Linear_Regression_with_NLP.ipynb) · [Random Forest](ML_model_evaluation/Randomforest.ipynb) · [XGBoost](ML_model_evaluation/XGBoost.ipynb)

## 5. Deep Learning Evaluation

A custom feedforward neural network was implemented using PyTorch to investigate deep learning for price regression.

### Architecture and Training

- 5,000-dimensional binary hashed bag-of-words input.
- Eight fully connected layers, including the output layer.
- ReLU activation functions in the hidden layers.
- Single continuous regression output.
- Mean Squared Error loss, Adam optimizer and learning rate of 0.001.
- Batch size of 64 and two training epochs.
- A 1% internal validation split from the training data.

```text
Input (5000)
    ↓
Linear (128) + ReLU
    ↓
Linear (64) + ReLU × 6
    ↓
Linear (1)
```

### Results

| Metric | Result |
|---|---:|
| Mean Absolute Error | $77.81 |
| Mean Squared Error | 13,569 |
| R² | 0.323 |

Although the neural network improved upon the basic linear regression baseline, XGBoost remained the stronger conventional approach in these experiments.

**Implementation:** [Neural Network Evaluation Notebook](ML_model_evaluation/Neural_Network.ipynb)

## 6. Frontier LLM Evaluation

Frontier language models were evaluated for their ability to estimate product prices directly from natural-language descriptions without task-specific fine-tuning or retrieval augmentation. Models were instructed to return a numerical price prediction without additional explanation.

| Model (recorded experiment identifier) | MAE (USD) | MSE | R² |
|---|---:|---:|---:|
| GPT-6 Luna | $44.35 | 7,883 | 0.606 |
| GPT-5.6 Terra | **$42.44** | 7,104 | 0.645 |
| Gemini 3.5 Flash Lite | $42.60 | **5,644** | **0.718** |

These results demonstrate the potential of pretrained language models for semantic price estimation. GPT-5.6 Terra achieved the lowest MAE among the standalone frontier configurations, while Gemini 3.5 Flash Lite achieved the lowest MSE and highest R² within that group.

**Implementation:** [Frontier Model Evaluation Notebook](frontier_evaluation/frontier_model_evaluation.ipynb)

## 7. Base Open-Weight Model Evaluation

Meta's [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B) base model was evaluated before fine-tuning to establish a reference point for domain-specific adaptation.

The model was loaded using 4-bit quantization through Transformers and bitsandbytes.

| Model | Quantization | MAE (USD) |
|---|---|---:|
| Base Llama 3.2 3B | 4-bit | $91.22 |

The baseline motivated task-specific adaptation before integrating Llama as a specialist price predictor.

**Implementation:** [Base Model Evaluation Notebook](open_source_evaluation/Base_Model_Evaluation.ipynb)

## 8. Parameter-Efficient Fine-Tuning with QLoRA

Llama 3.2 3B was adapted to product price estimation using Quantized Low-Rank Adaptation (QLoRA). Rather than updating all model parameters, QLoRA enables parameter-efficient training of low-rank adapters on a quantized pretrained model.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Base model | Llama 3.2 3B |
| Training method | Supervised Fine-Tuning (SFT) with QLoRA |
| Training dataset | 20,000 product prompt-completion pairs |
| Training validation subset | 500 examples |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.1 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Gradient accumulation | 1 |
| Maximum sequence length | 128 |
| Configured epochs | 1 |
| Optimizer | Paged AdamW 32-bit |
| Learning rate scheduler | Cosine |
| Warmup ratio | 0.01 |
| Weight decay | 0.001 |
| Checkpoint interval | 100 steps |
| Experiment tracking | Weights & Biases |
| Training environment | Google Colab |

The training pipeline used Hugging Face Transformers, PEFT, TRL and bitsandbytes. Intermediate adapter checkpoints were uploaded to Hugging Face Hub. The recorded training run was interrupted near the end of the configured epoch (609 of 625 steps shown); a saved adapter checkpoint was subsequently loaded for evaluation and deployment.

**Implementation:** [QLoRA Fine-Tuning Notebook](open_source_evaluation/Fine_Tuning_with_QLORA.ipynb)

## 9. Fine-Tuned Model Evaluation

The fine-tuned Llama model was evaluated against the quantized base model using held-out product examples.

| Model | MAE (USD) |
|---|---:|
| Base Llama 3.2 3B | $91.22 |
| QLoRA fine-tuned Llama 3.2 3B | **$57.50** |

**Fine-tuning impact: 36.97% reduction in Mean Absolute Error over the base model.**

The fine-tuned model achieved substantially better price prediction performance than the base model in these experiments. Its reported model memory footprint was approximately 2.27 GB (not total peak GPU memory usage). The resulting model serves as the specialist price prediction component within PriceLens.

**Implementation:** [Fine-Tuned Model Evaluation Notebook](open_source_evaluation/Fine_Tuned_Model_Evaluation.ipynb)

## 10. Retrieval-Augmented Generation

To enhance price estimation with relevant historical product information, a semantic retrieval pipeline was implemented using ChromaDB and Sentence Transformers.

### Knowledge Base

| Component | Configuration |
|---|---|
| Vector database | ChromaDB |
| Collection | products |
| Indexed products | 20,000 training records |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Stored documents | Standardized product descriptions |
| Metadata | Product category and price |
| Retrieval strategy | Semantic similarity search |
| Retrieved products | Top 5 |
| Frontier model | GPT-5.1 |

### Retrieval Pipeline

1. Convert the target product description into a dense embedding.
2. Retrieve five semantically similar products from ChromaDB.
3. Extract the retrieved descriptions and corresponding prices.
4. Construct a context-enriched price estimation prompt.
5. Generate a numerical price prediction using GPT-5.1.

The system also includes two-dimensional and three-dimensional t-SNE visualizations of the product embedding space.

### RAG Evaluation

| Metric | Result |
|---|---:|
| MAE | $39.94 |
| MSE | 5,290 |
| R² | 0.736 |

The RAG-based configuration achieved lower MAE than the standalone frontier configurations included in the experiments. The comparison is across different model configurations, rather than a same-model retrieval ablation.

**Implementation:** [Frontier and Ensemble Experiments](test_frontier_and_ensemble_agent.ipynb)

## 11. Hybrid Ensemble Modelling

PriceLens combines contextual price estimation from a retrieval-enhanced frontier model with domain-specific adaptation from the fine-tuned specialist model.

Multiple weighted ensemble configurations were evaluated.

| RAG weight | Specialist weight | MAE (USD) | MSE | R² |
|---:|---:|---:|---:|---:|
| 80% | 20% | $39.69 | 5,220 | 0.739 |
| 90% | 10% | **$39.58** | 5,221 | 0.739 |
| 70% | 30% | $41.12 | 5,404 | 0.730 |

The 90:10 configuration was selected based on its lowest recorded MAE.

```python
estimated_price = (
    0.9 * frontier_rag_prediction
    + 0.1 * specialist_prediction
)
```

The improvement over standalone RAG was marginal ($0.36 MAE), but the experiment demonstrates the integration and evaluation of complementary model architectures. The selected weights are exploratory: configurations were compared on the same benchmark and separate model calls were made, so the results are not evidence of a statistically significant improvement or an independently validated optimum.

**Implementation:** [Ensemble Agent](agents/ensemble_agent.py) · [Frontier and Ensemble Experiments](test_frontier_and_ensemble_agent.ipynb)

## 12. Consolidated Model Evaluation

The following table summarizes the twelve primary experimental configurations evaluated throughout the project.

| Category | Model / Configuration | MAE (USD) ↓ |
|---|---|---:|
| Traditional ML | Linear Regression | $99.29 |
| Traditional ML | Linear Regression with NLP | $80.87 |
| Traditional ML | Random Forest | $70.00 |
| Traditional ML | XGBoost | $68.32 |
| Deep Learning | PyTorch Neural Network | $77.81 |
| Frontier LLM | GPT-6 Luna | $44.35 |
| Frontier LLM | GPT-5.6 Terra | $42.44 |
| Frontier LLM | Gemini 3.5 Flash Lite | $42.60 |
| Base Open-Weight LLM | Llama 3.2 3B (4-bit) | $91.22 |
| Fine-Tuned LLM | QLoRA Llama 3.2 3B | $57.50 |
| Retrieval-Augmented LLM | GPT-5.1 + RAG | $39.94 |
| Hybrid Ensemble | RAG + QLoRA Specialist | **$39.58** |

### Evaluation Methodology

The consolidated benchmark uses 200 examples from the 1,000-example held-out test partition, with Mean Absolute Error (MAE) as the primary comparison metric. MAE measures the average absolute difference between the predicted and reference prices in USD.

The evaluation utilities also calculate Mean Squared Error (MSE), R², cumulative error trends and predicted-versus-actual price visualizations. The experiments use different model-specific representations, training configurations and inference procedures. Results should be interpreted as comparative experimental benchmarks rather than a fully controlled statistical study.

**Results:** [Consolidated Model Evaluation](model_evaluation_results.ipynb)

**Evaluation utilities:** [Local Evaluator](accessories/evaluator.py) · [LLM Evaluation Utility](util.py)

---

## 13. Autonomous Agentic System

The evaluated model architectures were integrated into an autonomous deal discovery application. The system uses LLM-driven tool calling to coordinate specialized components responsible for data acquisition, price estimation, retrieval, decision-making and notification delivery.

### Agentic Architecture

```mermaid
flowchart TD
    A[Gradio Dashboard: Local Timer or Public Button] --> B[Deal Agent Framework]
    B --> C[Autonomous Planning Agent]
    C -->|Scan tool| D[Scanner Agent]
    D --> E[DealNews RSS and Product Pages]
    E --> D
    D -->|Candidate deals| C
    C -->|Estimate tool| F[Ensemble Agent]
    F --> G[Groq Preprocessor]
    G --> H[Specialist Agent]
    G --> I[Frontier Agent]
    H --> J[QLoRA Llama 3.2 3B on Modal GPU]
    I --> K[ChromaDB Top-5 Retrieval]
    K --> L[GPT-5.1 with Retrieved Context]
    J --> M[Weighted Price Estimate]
    L --> M
    M -->|Validated estimate| C
    C --> N{Qualifying opportunity?}
    N -->|No| P[Complete without new deal]
    N -->|Yes| O{Public demo?}
    O -->|Yes| Q[Record Opportunity]
    O -->|No| R[Messaging Agent and Pushover]
    R -->|Successful notification| Q
    Q --> S[Deal Memory]
    S --> A
```

### Agent Responsibilities

| Agent | Responsibility |
|---|---|
| [Autonomous Planning Agent](agents/autonomous_planning_agent.py) | Orchestrates tools, evaluates opportunities and selects qualifying deals using GPT-5.1 |
| [Scanner Agent](agents/scanner_agent.py) | Retrieves and summarizes potential deals using RSS feeds and GPT-6 Luna structured outputs |
| [Specialist Agent](agents/specialist_agent.py) | Performs remote inference using the QLoRA fine-tuned Llama model |
| [Frontier Agent](agents/frontier_agent.py) | Retrieves comparable products and performs contextual price estimation with GPT-5.1 |
| [Ensemble Agent](agents/ensemble_agent.py) | Preprocesses descriptions and combines specialist and frontier predictions |
| [Messaging Agent](agents/messaging_agent.py) | Generates and delivers local deal notifications using GPT-6 Luna and Pushover |

### Execution Workflow

The planning agent initiates a scan across five DealNews RSS feeds (up to ten entries per feed). The scanner filters previously surfaced product URLs and selects up to five candidates with detailed descriptions and clear advertised prices.

The ensemble preprocesses the product description through GPT-OSS-20B on Groq, obtains specialist and frontier predictions, and combines the results. Potential savings are calculated programmatically:

```text
Estimated Savings = Estimated Product Value - Advertised Price
```

A qualifying opportunity must have estimated savings greater than $50. The selected opportunity is added to the application's deal memory and displayed in the dashboard. In local mode, the messaging agent sends a push notification before the opportunity is recorded.

![Execution logs showing specialist prediction, RAG, ensemble estimation and notification delivery](assets/agent_execution.png)

*Actual local execution: the fine-tuned specialist estimated $600, the retrieval-enhanced frontier model estimated $499, and the weighted ensemble returned $509.10 for a product advertised at $255.*

## 14. Reliability and Safeguards

The application incorporates deterministic safeguards to complement LLM-based decision-making:

- Pydantic structured output validation for scanned products.
- URL-based validation of scanned and evaluated deals.
- Rejection of non-positive, non-finite or malformed price estimates.
- Programmatic calculation and threshold validation of estimated savings.
- A maximum of 15 planning iterations.
- HTTP request timeouts and scraping error handling.
- Preprocessing rate-limit handling with a bounded retry.
- Notification failure handling and duplicate notification prevention within a run.
- Vector database existence and collection validation.
- Thread synchronization to prevent overlapping workflow executions within an application instance.
- Logging handler lifecycle management and HTML escaping of streamed logs.
- File-backed local opportunity memory and URL-based filtering of previously surfaced deals.

## 15. Interactive Dashboard

PriceLens provides a Gradio dashboard featuring previously discovered deals, advertised and estimated prices, estimated savings, source URLs, live agent execution logs and an interactive 3D visualization of up to 800 product embeddings.

![PriceLens local dashboard with a discovered deal, live logs and 3D embedding visualization](assets/dashboard_execution.png)

*Successful local workflow execution with the newly discovered opportunity and t-SNE visualization.*

### Push Notifications

The local messaging agent delivers deal summaries and source URLs through Pushover. The following screenshot captures an actual notification delivered during integration testing.

<p align="center">
  <img src="assets/push_notification.webp" alt="Pushover notification received for a discovered robot vacuum deal" width="520" />
</p>

### Operating Modes

| Feature | Local Mode | Public Demo |
|---|---|---|
| Automatic scanning | Configured for five-minute intervals while the interface is active | Disabled |
| Manual discovery button | No | Yes |
| Live AI inference | Yes | Yes |
| RAG and ensemble prediction | Yes | Yes |
| Personal push notifications | Yes | Disabled |
| Ten-minute scan cooldown | No | Yes, per running container |

## 16. Cloud Deployment

PriceLens is deployed using Modal, separating application orchestration from GPU-intensive specialist inference.

| Service | Infrastructure | Responsibility |
|---|---|---|
| `price-predictor-service` | NVIDIA T4 GPU | Fine-tuned Llama inference |
| `pricelens-web` | CPU container (2 CPUs, 4 GiB RAM) | Gradio dashboard, agent orchestration and RAG |

The CPU application communicates with the independently deployed GPU inference service through Modal's remote class interface. The GPU service uses a Modal Volume to cache Hugging Face model downloads.

The web deployment incorporates Gradio mounted on FastAPI, dependency installation using uv and the project lockfile, secure environment configuration using Modal Secrets, the existing ChromaDB data bundled into the image, scale-to-zero configuration, public demonstration mode and container-local cooldown and execution synchronization.

Both local and cloud-based workflows have been exercised successfully, including local Pushover notification delivery and public-mode notification suppression. The local repeat-trigger test used a temporary 60-second interval; the final local timer is configured for five minutes.

![Public PriceLens deployment on Modal showing the Discover Deals button and embedding visualization](assets/public_demo.webp)

*Public demonstration mode: manually trigger live deal discovery without sending personal notifications.*

**[Launch PriceLens](https://ranugaolitha1210--pricelens-web-web.us-east.modal.run)**

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data engineering | Hugging Face Datasets, NumPy, Pandas, Pydantic |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Language models | OpenAI, Gemini, Llama 3.2, GPT-OSS |
| Fine-tuning | Transformers, PEFT, TRL, bitsandbytes, QLoRA |
| LLM integration | OpenAI SDK, LiteLLM, Groq, Ollama |
| Retrieval | ChromaDB, Sentence Transformers |
| Data acquisition | Beautiful Soup, feedparser, Requests |
| Visualization | Plotly, Matplotlib, t-SNE |
| Web interface | Gradio, FastAPI |
| Cloud infrastructure | Modal, Hugging Face Hub, Google Colab |
| Experiment tracking | Weights & Biases |
| Notifications | Pushover |
| Dependency management | uv |

## Repository Structure

```text
PriceLens/
├── assets/                         # Dashboard and experimental screenshots
├── data_curation/
├── preprocessing/
├── final_dataset/
├── ML_model_evaluation/
├── frontier_evaluation/
├── open_source_evaluation/
├── agents/
│   ├── agent.py
│   ├── autonomous_planning_agent.py
│   ├── scanner_agent.py
│   ├── specialist_agent.py
│   ├── frontier_agent.py
│   ├── ensemble_agent.py
│   └── messaging_agent.py
├── accessories/
│   ├── batch.py
│   ├── deals.py
│   ├── evaluator.py
│   ├── items.py
│   ├── loader.py
│   ├── parser.py
│   ├── preprocessor.py
│   └── price_predictor_service.py
├── products_vectorstore/             # Required locally; not distributed here
├── test_agent_framework.ipynb
├── test_autonomous_agent.ipynb
├── test_frontier_and_ensemble_agent.ipynb
├── test_scanner_agent.ipynb
├── test_specialist_agent.ipynb
├── model_evaluation_results.ipynb
├── deal_agent_framework.py
├── pricelens.py
├── modal_web_app.py
├── log_utils.py
├── util.py
├── memory.json                      # Empty initial opportunity memory
├── pyproject.toml
├── uv.lock
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- OpenAI and Groq API credentials with access to the configured models.
- An authenticated Modal account and access to the specialist inference service in the appropriate workspace and environment.
- A populated `products_vectorstore/` directory containing the `products` ChromaDB collection (not included; create it using the vector-store preparation cells in `test_frontier_and_ensemble_agent.ipynb` with data you are authorized to use).
- Pushover credentials for local notifications.

Reproducing training and evaluation additionally requires access to the relevant Hugging Face datasets, model artifacts and API services. Some trained artifacts are private; repository access alone does not grant access to them.

### Installation

```bash
git clone https://github.com/ranuga-anthony/PriceLens-Portfolio.git
cd PriceLens-Portfolio
uv sync
```

### Environment Configuration

Copy `.env.example` to `.env` and fill in your own credentials:

```dotenv
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
PRICER_PREPROCESSOR_MODEL=groq/openai/gpt-oss-20b
PUSHOVER_USER=your_pushover_user_key
PUSHOVER_TOKEN=your_pushover_app_token
PUBLIC_DEMO=false
```

Keep credentials private. Do not commit the `.env` file.

### Run Locally

```bash
uv run pricelens.py
```

With the required vector database and specialist service available, the Gradio application launches locally. Setting `PUBLIC_DEMO=true` instead enables manual discovery without personal push notifications. A live scan uses the configured external APIs and remote specialist model.

### Deploy the Specialist Model

Authenticate Modal using `uv run modal setup` if necessary. Configure a Modal secret named `huggingface-secret` with an `HF_TOKEN` authorized to access the base model and trained adapter. Update the model identifiers in the inference service if using your own adapter. Ensure the token and model access are valid before deploying:

```bash
uv run modal deploy accessories/price_predictor_service.py
```

The deployment creates the `Price_Predictor` remote class in `price-predictor-service`. If the service is already deployed in your workspace, it does not need to be redeployed just to deploy the dashboard.

### Deploy the Web Application

Configure a Modal secret named `pricelens-api-keys` containing `OPENAI_API_KEY` and `GROQ_API_KEY`. With the specialist service available in the same Modal workspace and environment, deploy the web application from the project root:

```bash
uv run modal deploy modal_web_app.py
```

The web deployment configuration enables public demonstration mode automatically. Supply your own authorized vector store before deploying; the portfolio repository does not contain it.

## Limitations

- Price estimates are model-generated predictions, not verified market valuations or guaranteed savings.
- The curated dataset uses a weighted sample and is not representative of all retail products or price distributions.
- The experimental dataset was filtered to prices below $1,000; predictions for higher-priced live products may involve extrapolation.
- Product condition, regional pricing, availability and changing market conditions can affect prediction accuracy. Product descriptions may also contain price-related cues or inaccurate generated summaries.
- The benchmark uses a limited held-out sample, and ensemble weight selection is exploratory rather than independently validated.
- Live execution depends on external RSS feeds, API availability and cloud inference services.
- Public demonstration memory and cooldown state may reset when the cloud container restarts. The cooldown is not an absolute spending limit.
- Live inference consumes API and cloud compute resources.

## License

The project source code is licensed under the [MIT License](LICENSE).

Third-party datasets, model weights and derived data artifacts remain
subject to their respective licenses and applicable usage terms.

## Acknowledgements

PriceLens was developed as a hands-on AI engineering portfolio project inspired by the cumulative deal discovery project from Ed Donner's LLM Engineering course. The project builds upon the course's educational foundation through its own dataset preparation, recorded model evaluations, fine-tuning experiments, ensemble comparisons, application reliability improvements and public cloud deployment.

- [Ed Donner — LLM Engineering Course Repository](https://github.com/ed-donner/llm_engineering)
- [McAuley Lab — Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
- [Meta — Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B)

Third-party code, datasets and model artifacts remain subject to their applicable licenses and usage terms. Redistribution of derived datasets and vector-store contents must comply with the applicable source-data terms.

## Author

**Ranuga Anthony**

[GitHub](https://github.com/ranuga-anthony)

*End-to-end AI engineering, from large-scale data preparation and comparative model experimentation to autonomous agentic systems and cloud deployment.*
