from __future__ import annotations
import re
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from matdecision.core.interfaces import DecisionEncoder


class TinyTokenizer:
    """Byte tokenizer used ONLY for offline correctness tests; not a pretrained model."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [b + 2 for b in text.encode("utf-8")]


class TinyBackbone(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(258, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **kw):
        x = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        h, _ = self.rnn(x)
        h = h + x.cumsum(1) / torch.arange(1, x.shape[1] + 1, device=x.device).view(
            1, -1, 1
        )
        return SimpleNamespace(last_hidden_state=h)


def encode_prompt(tokenizer, state, question, classes, max_tokens):
    """Exact upstream single-question state_first layout, without silent truncation."""
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ids = encode("Context:\n" + state)
    ids += encode(f"\n\nQuestion: {question}\nOptions:")
    ids += encode("".join(f"\n({chr(65 + i)}) {c}" for i, c in enumerate(classes)))
    ids += encode("\nAnswer: (")
    if len(ids) > max_tokens:
        raise ValueError(
            f"Prompt has {len(ids)} tokens, budget {max_tokens}; choose an explicit shorter representation"
        )
    return ids


def tokenize_batch(tokenizer, states, task, max_tokens):
    rows = [
        encode_prompt(tokenizer, s, task["question"], task["classes"], max_tokens)
        for s in states
    ]
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer has neither pad nor EOS token")
    ids = torch.full((len(rows), max(map(len, rows))), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return dict(input_ids=ids, attention_mask=mask, slots=mask.sum(1) - 1)


class DecisionBackbone(DecisionEncoder):
    def __init__(self, backbone, tokenizer, label_weights, label_ids):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.register_buffer("label_weights", label_weights.detach().clone())
        self.register_buffer("label_ids", torch.tensor(label_ids, dtype=torch.long))
        self.hidden_size = label_weights.shape[1]
        self.external_backbone = False

    def tokenize(self, states, task, max_tokens):
        return tokenize_batch(self.tokenizer, states, task, max_tokens)

    def portable_keys(self):
        keys = super().portable_keys()
        if self.external_backbone:
            keys = {
                key for key in keys if not key.startswith("backbone.") or "lora_" in key
            }
        return keys

    def identity(self, config):
        return {
            key: value
            for key, value in config.items()
            if key not in {"frozen", "gradient_checkpointing"}
        }

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def hidden(self, tokens, graph_tokens=None):
        ids, mask, slots = (
            tokens["input_ids"],
            tokens["attention_mask"],
            tokens["slots"],
        )
        kwargs = dict(attention_mask=mask, use_cache=False, return_dict=True)
        if graph_tokens is None:
            kwargs["input_ids"] = ids
        else:
            embeddings = self.backbone.get_input_embeddings()(ids)
            k = graph_tokens.shape[1]
            kwargs["inputs_embeds"] = torch.cat(
                [graph_tokens.to(embeddings.dtype), embeddings], dim=1
            )
            kwargs["attention_mask"] = torch.cat(
                [mask.new_ones((mask.shape[0], k)), mask], dim=1
            )
            slots = slots + k
        # Never use no_grad here: frozen backbone must propagate gradients to graph tokens.
        hidden = self.backbone(**kwargs).last_hidden_state
        return hidden[torch.arange(ids.shape[0], device=ids.device), slots]

    def score(self, hidden):
        return F.linear(hidden, self.label_weights.to(hidden.dtype)).float()

    def forward(self, tokens, graph_tokens=None):
        return self.score(self.hidden(tokens, graph_tokens))


def _load_tiny(config, classes):
    tokenizer = TinyTokenizer()
    backbone = TinyBackbone(config.get("hidden_size", 32))
    ids = [tokenizer.encode(chr(65 + i))[0] for i in range(len(classes))]
    model = DecisionBackbone(backbone, tokenizer, backbone.embedding.weight[ids], ids)
    if config.get("frozen", False):
        model.requires_grad_(False)
    model.test_only = True
    return model


def _load_this_that(config, classes):
    revision = config.get("revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pin the Hugging Face model revision to a full commit SHA")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["name"], revision=revision, trust_remote_code=False
    )
    label_ids = [
        tokenizer.encode(chr(65 + i), add_special_tokens=False)
        for i in range(len(classes))
    ]
    if any(len(x) != 1 for x in label_ids) or len(set(x[0] for x in label_ids)) != len(
        classes
    ):
        raise ValueError("Candidate labels must be distinct single tokens")
    label_ids = [x[0] for x in label_ids]
    dtype = getattr(torch, config.get("dtype", "bfloat16"))
    lm = AutoModelForCausalLM.from_pretrained(
        config["name"], revision=revision, dtype=dtype, trust_remote_code=False
    )
    backbone = lm.model
    model = DecisionBackbone(
        backbone, tokenizer, lm.get_output_embeddings().weight[label_ids], label_ids
    )
    model.requires_grad_(False)
    model.external_backbone = True
    lora = config.get("lora")
    if lora:
        from peft import LoraConfig, get_peft_model

        targets = lora["target_modules"]
        if not targets:
            raise ValueError("LoRA target modules must be explicitly selected")
        names = [n for n, m in backbone.named_modules() if isinstance(m, nn.Linear)]
        missing = [
            t for t in targets if not any(n == t or n.endswith("." + t) for n in names)
        ]
        if missing:
            raise ValueError(
                f"LoRA targets not found: {missing}; linear modules: {names}"
            )
        model.backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=lora.get("rank", 16),
                lora_alpha=lora.get("alpha", 32),
                lora_dropout=lora.get("dropout", 0.05),
                target_modules=targets,
                bias="none",
            ),
        )
        if config.get("gradient_checkpointing", True):
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    return model


def load_decision(config, classes):
    """Compatibility factory; model selection is extensible through registration."""
    from matdecision.core.config import ensure_builtins
    from matdecision.core.registry import DECISION_ENCODERS

    ensure_builtins()
    family = config.get("family", "this_that")
    model = DECISION_ENCODERS.create(family, config, classes)
    if not isinstance(model, DecisionEncoder):
        raise TypeError("Decision factory must return DecisionEncoder")
    model.registry_identity = ("DECISION_ENCODERS", family)
    return model
