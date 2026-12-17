---
base_model: Qwen/Qwen3.5-2B
library_name: peft
license: other
language:
- en
tags:
- contract-nli
- legal
- lora
- sft
- adaption
- autoscientist
---

# Verdict-2B: ContractNLI with Label-Only Fine-Tuning

**A 2B-parameter model that reads an NDA and judges whether it supports a claim, going from 55.6% to 85.5% accuracy, and that learned to quote its evidence without ever being shown any.**

This is a LoRA adapter for `Qwen/Qwen3.5-2B`, fine-tuned on ContractNLI **verdicts only** (Entailment / Contradiction / NotMentioned) with Adaption AutoScientist. No evidence spans or rationales were used as supervision. Built by Joshi Sankarsh (`aiUserJoshi`) for the Adaption x HackCulture Adaptive Intelligence Challenge. It applies the label-only recipe from [PwC's study](https://arxiv.org/abs/2610.06962) at a much smaller scale.

## Highlights

- **+29.94 points of verdict accuracy:** 55.57% to 85.51% on all 2,091 ContractNLI test examples. The 95% confidence interval is [+27.02, +32.90] points (contract-clustered bootstrap).
- **Macro F1 from 0.4593 to 0.8217.**
- **Competitive with much larger systems on verdicts:** above the PwC-reported untuned Qwen3.5-9B, Claude Sonnet 4.6, Gemma-4-31B and gpt-5.2, and 4.1 points behind PwC's fine-tuned 9B. These reference numbers come from a different setup and were not rerun, and the comparison is a task-tuned 2B model against untuned models.
- **Quoted evidence without evidence supervision:** the share of rows whose quotes all match the contract (normalized) rose from 50.67% to 73.48%.
- **Contradiction recall from 14% to 68%** (31/220 to 150/220).
- **Gains everywhere:** accuracy improved on all 17 hypotheses, and the model fixed 734 base-model errors while introducing 108.
- **Small and fully reproducible:** each model was evaluated on a single 15 GB Tesla T4 GPU. The release includes raw predictions, rendered prompts, evaluator code, pinned revisions and a dataset hash.

This repository contains an adapter, not a standalone model. The base checkpoint is also required.

**Not legal advice.** The model was trained and tested on NDAs only.

## Quickstart

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3.5-2B"
adapter = "aiUserJoshi/qwen3.5-2b-contractnli-verdict-only"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
# Build prompts with tok.apply_chat_template(..., enable_thinking=False)
```

## Results

Test set: ContractNLI canonical test split, 123 contracts, 2,091 rows (1,188 evidence-bearing rows). Same prompt, decoding and scorer for both models.

Protocol `faithful-kaggle-parallel-v2`: a transcription of PwC's faithful prompt (not a byte-verified reproduction), greedy decoding (temperature 0.0, seed 42), `max_model_len=8192`, `max_tokens=900`, complete rendered input capped at 7,260 tokens, trimming only the contract prefix when needed. No grammar-constrained decoding or post-hoc answer repair is used.

| Metric | Qwen3.5-2B (base) | Qwen3.5-2B (this adapter) | Paired lift | 95% CI (contract-clustered bootstrap) |
|---|---|---|---|---|
| **Verdict accuracy (n=2,091)** | 55.57% | **85.51%** | +29.94 pts | [+27.02, +32.90] pts |
| **Macro F1 (n=2,091)** | 0.4593 | **0.8217** | +0.3624 | [+0.3299, +0.3953] |
| Strict full-output schema compliance (n=2,091) | 49.35% | 87.04% | +37.69 pts | n/a |
| Valid-verdict JSON extraction rate (n=2,091) | 97.47% | 96.51% | -0.96 pts | n/a |
| Strict all-verbatim quote rate (n=1,188) | 35.35% | 52.02% | +16.67 pts | n/a |
| Normalized all-quotes match rate (n=1,188) | 50.67% | 73.48% | +22.81 pts | n/a |
| Unique-token overlap F1 (n=1,188) | 0.3787 | 0.6436 | +0.2649 | n/a |

Scoring notes:
- Unparseable outputs count as incorrect. False NotMentioned predictions on evidence-bearing rows stay in the 1,188 denominator with zero recovered evidence.
- Part of the schema-compliance gain is format learning, and the tuned model's valid-verdict extraction rate is slightly lower than the base model's. Both are shown above in full.

### What improved

- Correct verdicts rose from 1,162 to 1,788 out of 2,091.
- The tuned model corrected 734 base errors and introduced 108 errors on previously correct examples.
- Accuracy improved on all 17 hypothesis IDs.
- Contradiction recall rose from 31/220 (14.09%) to 150/220 (68.18%).
- Confidence intervals resample whole contracts using 2,000 paired bootstrap replicates. They measure sampling uncertainty, not variation across training runs.
- Output budget: 28 tuned outputs and 11 base outputs hit the token limit; 73 tuned and 53 base outputs had no valid verdict. All remain in the denominator and count as incorrect.

### How it compares (PwC-reported references, not rerun)

These come from a different setup (larger context window, their own harness) and are shown for context. Most are untuned models.

| System | Verdict acc | Macro F1 | All-verbatim quotes |
|---|---|---|---|
| Qwen3.5-9B (untuned) | 0.747 | 0.701 | 59.7% |
| Claude Sonnet 4.6 | 0.771 | 0.718 | 70.9% |
| Gemma-4-31B | 0.786 | 0.748 | 77.5% |
| Qwen3.5-9B (RSFT) | 0.797 | 0.758 | 70.1% |
| gpt-5.2 | 0.808 | 0.771 | 48.7% |
| Qwen3.5-9B (label-only SFT) | 0.896 | 0.860 | 72.9% |
| **Qwen3.5-2B, this adapter (our eval)** | **0.855** | **0.822** | **52.0% strict** |

On verdicts, the 2B adapter lands above every untuned model listed and within 4.1 points of PwC's fine-tuned 9B. On quote fidelity, larger systems still lead, and this adapter never saw evidence labels. Metric definitions and context limits differ, so read the rows as context, not a strict ranking.

## Reproduce the evaluation

Download [contractnli_2b_results.zip](./contractnli_2b_results.zip). The archive includes raw base/tuned predictions, exact rendered prompts and input token IDs, the canonical test data, evaluator scripts, model revisions, package versions, logs, truncation audits and metrics. Existing saved outputs can be inspected without a GPU.

The completed evaluation used two Tesla T4 GPUs, one per model. Run the following from a terminal in a compatible environment with two GPUs and sufficient disk space:

```bash
python -m pip install vllm==0.35.0 scikit-learn huggingface_hub
python -m zipfile -e contractnli_2b_results.zip contractnli_eval
cd contractnli_eval
python contractnli_kaggle_run.py --model 2b --data test_eval.json --out rerun_2b
```

Use a new output directory for a new experiment. Refer to `manifest.json` for the complete recorded environment: torch 2.14.0, vLLM 0.35.0, transformers 5.25.1, huggingface-hub 2.7.0, numpy 2.4.6 and scikit-learn 1.10.0. Dependency resolution and GPU compatibility must be checked on a different host.

The runtime identifies this base as `Qwen3_5ForConditionalGeneration`; the evaluated path uses vLLM in text-only mode with image/video limits set to zero. The tuned worker attaches the adapter with `LoRARequest` and uses the saved adapter tokenizer. Both workers use the same chat template, `enable_thinking=False`, identical tokenized inputs, temperature 0 and a 900-token output budget.

Pinned evaluation artifacts:

- Base: `Qwen/Qwen3.5-2B` at `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Adapter: `aiUserJoshi/qwen3.5-2b-contractnli-verdict-only` at `5c2647f6652bcdd21056a119a7d8ad373061566a`.
- Protocol: `faithful-kaggle-parallel-v2`.
- Dataset SHA-256: `f44c9f5d3f12e0b9479cf056890677e41d8384c2b5a6f02018407453e3f02085`.

Require `complete: true` for both model entries in `metrics.json`. A successful notebook exit alone is insufficient. The recorded run took about 68 minutes including setup, with concurrent generation passes of 26.4 minutes (base) and 51.8 minutes (tuned). These timings are run-specific, not a standardized speed benchmark.

## Training and provenance

- Base checkpoint: `Qwen/Qwen3.5-2B`.
- Platform: [Adaption AutoScientist](https://adaptionlabs.ai), instruction tuning / SFT with LoRA.
- Uploaded data: 6,477 verdict-only examples from 381 ContractNLI training contracts, with 17 hypotheses per contract. A separate 42-contract / 714-example validation subset was reserved externally.
- Platform-reported internal split: 6,067 training examples and 410 internal validation examples. Document-level separation of this internal split has not been verified.
- No synthetic domain or diversity expansion rows were added.
- Training completions contained verdicts only. Gold evidence spans and rationales were never used as supervision, augmentation or filtering signals.
- Adapter precision: AutoScientist reports BF16 mixed-precision training with FP32 master LoRA weights exported as FP32 tensors. Evaluation used float16 inference.

### Exported AutoScientist recipe

This is the recipe reported by the platform's exported model card. The `adapter_config.json` in this repository is authoritative for the LoRA settings of the released adapter.

```json
{
  "job_id": "bd54d232-3157-49f0-8be7-8b6a3f6e4bdb",
  "training_experiment_id": "a2806259-f06c-4a30-83c1-63de827d9abe",
  "original_model_name": "Qwen/Qwen3.5-2B",
  "training_method": "sft",
  "training_type": "lora",
  "data_format": "chat",
  "hyperparams": {
    "lora": true,
    "lora_r": 64,
    "n_evals": 5,
    "n_epochs": 1,
    "batch_size": "max",
    "lora_alpha": 128,
    "lora_dropout": 0.05,
    "min_lr_ratio": 0.1,
    "warmup_ratio": 0.03,
    "weight_decay": 0.05,
    "learning_rate": 0.00005,
    "max_grad_norm": 1,
    "base_model_size": "2B",
    "train_on_inputs": false,
    "lr_scheduler_type": "cosine",
    "scheduler_num_cycles": 0.5,
    "lora_trainable_modules": "k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj"
  }
}
```

### Platform preference evaluation (separate from ContractNLI)

AutoScientist reported a 67% adapted / 33% base preference win share on its dataset evaluation, and 41% adapted / 59% base on its broader legal-domain evaluation. These are platform win rates, not ContractNLI accuracy. Together they describe the adapter's profile: a specialist for contract-verdict judgments, not a general legal assistant.

## Metric definitions

- **Strict all-verbatim:** every quoted span is an exact substring of the contract.
- **Normalized match:** lowercases text, removes characters outside `\w` and whitespace, then collapses whitespace before substring checks.
- **Unique-token overlap F1:** `2 * |P ∩ G| / (|P| + |G|)`, where P and G are sets of normalized words across predicted quotes and gold spans. It is averaged over the fixed 1,188 evidence-bearing rows, with missing or invalid evidence scored zero. It is not PwC's pooled evidence-span F1, so it is not compared against their number.

## Scope and next steps

**Scope.** Trained and evaluated on NDAs with ContractNLI's 17 fixed hypotheses. It is intended as a specialist verdict-and-citation model for this task, not general legal advice or a general legal assistant.

**Evaluation notes.**
- 2 of 123 test contracts (34 of 2,091 rows) were trimmed to fit the 7,260-token cap, and no gold evidence was removed.
- Frontier-model rows are external, untuned and not rerun.
- A copied quote is not necessarily logically sufficient evidence; 52.02% of evidence-bearing rows have every quote matched exactly.

**Next steps.**
- Train with some hypotheses held out, to measure transfer to unseen questions.
- Repeat with multiple seeds, to measure variation across training runs.
- Compare against an evidence-supervised variant.

## Data and licenses

- ContractNLI (CC BY 4.0): Koreeda & Manning, "ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts", Findings of EMNLP 2021.
- Base model: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), listed under Apache-2.0.
- Adapter metadata retains the original AutoScientist export's `license: other`. This card does not assign new licensing terms to the adapter; the base license alone does not specify the adapter author's release terms.
- Method reference: arXiv:2610.06962.

```bibtex
@inproceedings{koreeda-manning-2021-contractnli-dataset,
  title = {{C}ontract{NLI}: A Dataset for Document-level Natural Language Inference for Contracts},
  author = {Koreeda, Yuta and Manning, Christopher D.},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2021},
  year = {2021},
  pages = {1907--1919}
}
```