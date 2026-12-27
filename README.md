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
- **Fair Baseline Comparison:** Evaluates `TF-IDF (1–2 n-grams) + Logistic Regression` vs fine-tuned `distilbert-base-uncased` on the exact same untouched official test split.
- **Confidence Calibration for Agentic AI:** Includes threshold sensitivity analysis (`0.40` to `0.90`) showing automated coverage vs. selective accuracy.
- **Structured Tool-Call JSON Output:** Returns predicted intent, confidence score, top-k candidates, escalation flag, and routed tool description—ready to plug into LLM / Agent workflows.
- **Interactive Streamlit Demo (`app.py`):** Clean UI with sample queries, threshold slider, top-k probability chart, and raw JSON tool-call payload.

---

## Dataset

- **Dataset:** [`legacy-datasets/banking77`](https://huggingface.co/datasets/legacy-datasets/banking77) (parquet mirror of `PolyAI/banking77`, **CC-BY-4.0**)
- **Size:** **13,083** retail banking customer queries (**10,003** train / **3,080** test) across **77** intents
- **Validation Split:** Stratified 85/15 split created from the official training split; the official 3,080-row test split is reserved strictly for final evaluation.

---

## Benchmark Results (Test Split)

> Run `fintech_intent_router_dl.ipynb` on Google Colab (T4 GPU) and replace the placeholders below with your generated `metrics.json` values and charts.

| Model | Test Accuracy | Test Macro F1 | Test Weighted F1 | Top-3 Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression *(Baseline)* | `TBD` | `TBD` | `TBD` | — |
| **DistilBERT (Fine-Tuned, PyTorch)** | **`TBD`** | **`TBD`** | **`TBD`** | **`TBD`** |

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
3. Run all cells.
4. Download the generated `metrics.json` and `fig_*.png` charts and commit them to this repo, and optionally push the saved weights (`./fintech_intent_router_best`) to **Hugging Face Hub** (see the final optional cell in the notebook).

### 2. Run the Streamlit Demo Locally
```bash
git clone https://github.com/ahmedelnbrawee/fintech-intent-router-dl.git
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
