"""
Agentic AI Tool Router powered by a fine-tuned DistilBERT intent classifier.

Maps 77 fine-grained retail banking intents (BANKING77) into structured
agent tool calls with confidence-based human escalation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_PATH = "./fintech_intent_router_best"
DEFAULT_THRESHOLD = 0.65

TOOL_DESCRIPTIONS: Dict[str, str] = {
    "card_operations_tool": "Handles physical/virtual card activation, delivery, PIN, contactless, limits, and lost/stolen card actions.",
    "payments_disputes_tool": "Handles refunds, duplicate charges, pending/declined payments, direct debits, and charge disputes.",
    "transfers_wallet_tool": "Handles bank transfers, top-ups, account balances, cash withdrawals, and wallet funding issues.",
    "fx_international_tool": "Handles currency exchange rates, FX fees, multi-currency cards, and international country support.",
    "identity_security_tool": "Handles KYC/identity verification, passcode resets, source-of-funds checks, and account security.",
    "account_support_tool": "Handles general account inquiries, age limits, personal details, and account termination requests.",
    "escalate_to_human_agent": "Fallback queue for ambiguous or low-confidence queries requiring human-in-the-loop review.",
}


def map_intent_to_tool(intent: str, confidence: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Route a predicted banking intent to the appropriate agent tool name."""
    if confidence < threshold:
        return "escalate_to_human_agent"

    name = intent.lower()

    if any(k in name for k in ["verify", "passcode", "identity", "compromised", "lost_or_stolen"]):
        return "identity_security_tool"
    if any(k in name for k in ["card", "pin", "contactless", "apple_pay", "visa_or_mastercard"]):
        return "card_operations_tool"
    if any(k in name for k in ["refund", "charge", "payment", "pending", "declined", "dispute", "direct_debit"]):
        return "payments_disputes_tool"
    if any(k in name for k in ["transfer", "top_up", "topping_up", "balance", "cash", "atm", "receiving_money"]):
        return "transfers_wallet_tool"
    if any(k in name for k in ["exchange", "currency", "currencies", "country"]):
        return "fx_international_tool"
    return "account_support_tool"


@dataclass
class IntentRouter:
    """Inference wrapper for fine-tuned BANKING77 DistilBERT model."""

    model_name_or_path: str = DEFAULT_MODEL_PATH
    max_length: int = 128

    def __post_init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name_or_path)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def route(
        self,
        query: str,
        threshold: float = DEFAULT_THRESHOLD,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Predict intent distribution and return a structured agent tool-call payload."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must be a non-empty string.")

        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        k = min(max(1, top_k), probs.shape[0])
        top_probs, top_indices = torch.topk(probs, k=k)

        candidates: List[Dict[str, Any]] = [
            {
                "intent": self.id2label[int(idx.item())],
                "confidence": round(float(prob.item()), 4),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        best_intent = candidates[0]["intent"]
        best_conf = candidates[0]["confidence"]
        routed_tool = map_intent_to_tool(best_intent, best_conf, threshold=threshold)
        escalated = routed_tool == "escalate_to_human_agent"

        return {
            "query": cleaned,
            "predicted_intent": best_intent,
            "confidence": best_conf,
            "threshold": threshold,
            "escalated_to_human": escalated,
            "routed_tool": routed_tool,
            "tool_description": TOOL_DESCRIPTIONS[routed_tool],
            "top_k_candidates": candidates,
        }


if __name__ == "__main__":
    router = IntentRouter()
    sample_queries = [
        "My card still hasn't arrived after two weeks",
        "I was charged twice for the same coffee shop order",
        "How do I convert USD to EUR with lower fees?",
        "I need to verify my identity again to unlock my account",
        "Something feels weird with my app today",
    ]
    for q in sample_queries:
        print(router.route(q))
