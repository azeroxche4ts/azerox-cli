---
name: llm-customization
description: Choose and implement LLM customization strategies—prompting, RAG (vector retrieval), LoRA/QLoRA fine-tuning (JSONL datasets, TRL/PEFT/Unsloth), and tool use.
---

# LLM Customization & Adaptation Guide

Use this skill when designing, adapting, or troubleshooting custom AI behavior, domain knowledge, or dataset pipelines.

## Decision Rule of Thumb
Start with **Prompting**, add **RAG** if the model needs your changing/private data, add **Tool Use** for actions/APIs, and **Fine-tune** only if style, format, or domain behavior still isn't consistent.

## 1. Prompting (No Training)
- Put explicit rules, constraints, output format, and a few few-shot examples directly in the system prompt.
- Fastest iteration loop; often sufficient without extra infrastructure.

## 2. RAG (Give It Knowledge)
- Chunk and index documents in a vector database (e.g., Chroma, FAISS, Qdrant, pgvector) and retrieve top-k relevant snippets at query time.
- Use when the model needs private, large, or frequently changing facts without modifying model weights.

## 3. Fine-Tuning (Teach It Behavior)
- Train open models (Llama, Qwen, Mistral) efficiently using **LoRA** / **QLoRA** with **Hugging Face TRL / PEFT**, **Unsloth**, or a hosted fine-tuning API.
- Use for consistent tone, strict schemas/formats, or specialized domain behavior.

### Preparing Fine-Tuning Data
1. **Curate quality over quantity**: a few hundred to a few thousand clean, high-signal examples outperform a large noisy dataset.
2. **Use consistent JSONL chat format**:
   ```json
   {"messages":[{"role":"user","content":"question"},{"role":"assistant","content":"ideal answer"}]}
   ```
3. **Clean the dataset**: deduplicate rows, remove errors, and eliminate conflicting answers for similar prompts.
4. **Hold out an evaluation split**: keep a clean validation/test set aside to measure behavior before and after training.

## 4. Tool Use (Give It Abilities)
- Define typed function/JSON-schema tools (calculators, DB queries, web/API calls, generators) so the model decides when to invoke external capabilities at runtime.
