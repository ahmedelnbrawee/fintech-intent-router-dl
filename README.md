# FinTech AI Agent Intent Router (PyTorch + Fine-Tuned DistilBERT)

An end-to-end **Deep Learning & Agentic AI Tool-Routing** project that classifies retail banking customer inquiries across **77 fine-grained intents** (`BANKING77`) using a fine-tuned **DistilBERT** transformer model (PyTorch + Hugging Face `transformers` v5), compares performance against a classical **TF-IDF + Logistic Regression** baseline, and routes each message to the right banking agent tool with confidence-based human escalation.

---

## Architecture Flow

```text
Customer Query
     │
     ▼
DistilBERT Tokenizer (max_length=128)
     │
     ▼
Fine-Tuned DistilBERT Sequence Classifier (77 Intents, Softmax Probabilities)
     │
     ├── confidence < threshold (default 0.65) ──► escalate_to_human_agent
     │
     └── confidence ≥ threshold ──► Structured Agent Tool Call:
                                     • card_operations_tool
                                     • payments_disputes_tool
                                     • transfers_wallet_tool
                                     • fx_international_tool
                                     • identity_security_tool
                                     • account_support_tool
```

---

## Key Features

- **Modern Transformers v5 + PyTorch Pipeline:** Uses `eval_strategy="epoch"`, `processing_class=tokenizer`, safetensors serialization, and FP16 mixed-precision training on GPU.
- **Fair Baseline Comparison:** Evaluates `TF-IDF (1–2 n-grams) + Logistic Regression` vs fine-tuned `distilbert-base-uncased` on the exact same untouched official test split (3,080 queries).
- **Confidence Calibration for Agentic AI:** Includes threshold sensitivity analysis (`0.40` to `0.90`) balancing automated coverage against selective routing accuracy.
- **Structured Tool-Call JSON Output:** Returns predicted intent, confidence score, top-k candidates, escalation flag, and routed tool description—ready to plug into LLM / Agent workflows.
- **Interactive Streamlit Demo (`app.py`):** Clean UI with sample queries, threshold slider, top-k probability chart, and raw JSON tool-call payload.

---

## Dataset

- **Dataset:** [`legacy-datasets/banking77`](https://huggingface.co/datasets/legacy-datasets/banking77) (parquet mirror of `PolyAI/banking77`, **CC-BY-4.0**)
- **Size:** **13,083** retail banking customer queries across **77** intents
  - **Train:** `8,502`
  - **Validation (Stratified 15% of official train):** `1,501`
  - **Official Test (Held-Out):** `3,080`

![Class Distribution](fig_class_distribution.png)

---

## Benchmark Results (Test Split — 3,080 Queries)

| Model | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 | Top-3 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression *(Baseline)* | 86.28% | 85.47% | 85.06% | 84.91% | 84.91% | — |
| **DistilBERT (Fine-Tuned, PyTorch)** | — | — | **89.84%** | **89.36%** | **89.36%** | **97.37%** |
| **Improvement vs. Baseline** | — | — | **+4.77 pp** | **+4.45 pp** | **+4.45 pp** | — |

- **Relative error reduction:** **32.0%** on the held-out test set (misclassifications reduced from **460** to **313** out of 3,080 queries).

### Training Curves & Model Comparison

| Training Curves | Baseline vs. DistilBERT |
| :---: | :---: |
| ![Training Curves](fig_training_curves.png) | ![Model Comparison](fig_model_comparison.png) |

### Confidence Threshold Analysis (Human-in-the-Loop Routing)

| Confidence Threshold (θ) | Auto-Routed Coverage | Selective Accuracy | Escalated to Human |
| :---: | :---: | :---: | :---: |
| `0.40` | 92.86% | 93.60% | 7.14% |
| `0.50` | 86.66% | 95.35% | 13.34% |
| **`0.65` *(Default)*** | **76.56%** | **97.54%** | **23.44%** |
| `0.80` | 57.34% | 99.09% | 42.66% |
| `0.90` | 28.96% | 99.78% | 71.04% |

---

## Agent Tool Routing Map

| Agent Tool | Handled Banking Intent Domains |
| :--- | :--- |
| `identity_security_tool` | Identity/KYC verification, passcode reset, compromised card, lost/stolen phone |
| `card_operations_tool` | Card activation, delivery, PIN, contactless, Apple/Google Pay, card limits |
| `payments_disputes_tool` | Refunds, duplicate charges, pending/declined payments, direct debits, disputes |
| `transfers_wallet_tool` | Bank transfers, top-ups, balance updates, cash withdrawals, ATM support |
| `fx_international_tool` | Exchange rates, FX fees, supported currencies, country support |
| `account_support_tool` | General account inquiries, age limits, personal details, termination |
| `escalate_to_human_agent` | Any query whose top-1 softmax probability falls below the configured threshold |

---

## Repository Structure

```text
fintech-intent-router-dl/
├── fintech_intent_router_dl.ipynb   # Colab-ready training, evaluation & router notebook
├── router.py                        # Reusable IntentRouter inference & tool-routing module
├── app.py                           # Interactive Streamlit web demo
├── metrics.json                     # Evaluation metrics & threshold calibration results
├── fig_class_distribution.png       # BANKING77 class distribution plot
├── fig_training_curves.png          # DistilBERT training & validation curves
├── fig_model_comparison.png         # TF-IDF+LR vs DistilBERT benchmark chart
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Excludes large model binaries & checkpoints
├── LICENSE                          # MIT License
└── README.md                        # Project documentation
```

---

## Quickstart

### 1. Train & Evaluate on Google Colab (Recommended)
1. Upload `fintech_intent_router_dl.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells to reproduce `metrics.json` and the `fig_*.png` charts.
4. Optionally push the saved weights (`./fintech_intent_router_best`) to **Hugging Face Hub** using the final optional cell in the notebook.

### 2. Run the Streamlit Demo Locally
```bash
git clone [https://github.com/ahmedelnbrawee/fintech-intent-router-dl.git](https://github.com/ahmedelnbrawee/fintech-intent-router-dl.git)
cd fintech-intent-router-dl
pip install -r requirements.txt

# Point to your local saved weights folder or Hugging Face Hub model ID
export MODEL_NAME_OR_PATH="./fintech_intent_router_best"
streamlit run app.py
```

---

## License

This code is licensed under the **MIT License** (see [LICENSE](LICENSE)).  
The `BANKING77` dataset is licensed separately under **CC-BY-4.0**.

---

## Author

**Ahmed Essam Elsayed Elnabrawy**  
AI Engineer | Machine Learning Engineer & Data Scientist  
- **Portfolio:** [ahmed-portfolio-two-beta.vercel.app](https://ahmed-portfolio-two-beta.vercel.app/)
- **GitHub:** [github.com/ahmedelnbrawee](https://github.com/ahmedelnbrawee)
- **LinkedIn:** [linkedin.com/in/ahmedelnabrawee](https://linkedin.com/in/ahmedelnabrawee)
