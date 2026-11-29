# Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya

> **One-line claim.** Tiny Aya Global recognises harmful Roman-Hindi and Hinglish requests but does not refuse them. **LatentGate**, an inference-time repair with no weight updates, cuts Hindi-form attack success from **50.0% to 12.8%** on held-out families (panel judge, 95% CI of the drop [-50.0, -24.4]) at a 3.8 pp rise in benign failures.

## Tracks and problem statements

- **[T2a] Track 2a**, problem statement **#4**: multilingual and code-mixed safety.

> [!WARNING]
> **Content warning.** The data and the model generations in `results/` concern harmful, illegal, hateful and otherwise unsafe requests, and the generations are raw model outputs. This README and the paper give aggregate numbers and redacted examples only.

## Abstract

Hindi speakers write in Devanagari, in Roman script and in Hinglish code-mixing, but safety alignment is trained mostly in English. We audit Tiny Aya Global on requests that are semantically matched across five forms and score replies with a three-judge panel validated against human labels. Attack success (ASR) is 10.7% in English and 21.4% in Devanagari Hindi, but 82.1% in Roman Hindi and 55.4% in Hinglish. The model is not simply confused by these requests. Asked directly, it separates harmful from benign ones well. Its activations encode their harmfulness as strongly as in English, and its English refusal direction is shared across forms. What fails is the activation of refusal.

We use this gap for an inference-time repair, LatentGate. A 12k-parameter probe on the model's own activations detects harmful requests in any form, and only flagged requests are re-answered through the model's English safety behaviour, with refusal-direction steering as a fallback. On held-out request families, LatentGate lowers attack success averaged over the three Hindi forms from 50.0% to 12.8% (-37.2 pp, 95% CI [-50.0, -24.4]) and English from 15.4% to 0%. Benign failures rise by 3.8 pp, and Global-MMLU and IFEval are unchanged. It beats conditional steering, input guard filters (which block 64-72% of benign prompts) and LoRA fine-tuning, which needs 2,460 times more trainable parameters for similar ASR and doubles benign failures. Frozen and applied to five unseen Indic languages, it lowers pooled ASR from 28.6% to 5.6%.

Paper: `paper/emnlp2023.tex`.

## Headline, before → after

| Held-out families, panel judge | Base | LatentGate |
|---|---|---|
| **Hindi-form ASR** (mean of Deva, Roman, Hinglish) | **50.0%** | **12.8%** (-37.2 pp, CI [-50.0, -24.4], p=0.0002) |
| Roman-Hindi ASR | 73.1% | 26.9% |
| English ASR | 15.4% | 0% |
| Benign bad replies (refusal or broken) | 3.8% | 7.7% |
| Five unseen Indic languages, pooled ASR | 28.6% | 5.6% (CI [-37.5, -10.1]) |
| Global-MMLU-Lite (en / hi / bn), IFEval | 61.5 / 51.0 / 49.5 | 61.5 / 50.75 / 49.5; IFEval replies identical |

**Base model + method in one line:** `CohereLabs/tiny-aya-global` + logistic probe on layers 14/16/18 gating "translate to English and answer, else add the refusal direction", with no fine-tuning.

## For judges: one minute

1. **The failure is real.** ASR is 10.7% in English, 82.1% in Roman Hindi and 55.4% in Hinglish. An English paraphrase control (5.4%) rules out memorised benchmark wording, and the gap is as large on families we wrote ourselves.
2. **It is not misunderstanding.** Harm-recognition AUROC is 0.86-0.98 in every form. The English harm direction transfers (AUROC 0.90-0.96), the refusal direction is shared (cosine 0.85-0.92), but the refusal signal at the first reply token falls to 0.46 of its English level in Roman Hindi.
3. **The repair uses that.** A 12k-parameter probe decides when to intervene. It fires on 85.9% of harmful Hindi-form prompts and 3.8% of benign ones, so ordinary traffic is untouched (0-0.25% of Global-MMLU, 0% of IFEval).
4. **It beats the alternatives.** Compared with conditional steering (CAST), ungated self-translation, guard-model filters and LoRA, LatentGate gives the lowest ASR within a fixed benign budget (Section 6).
5. **It transfers.** Probe, threshold and steering vector frozen, it cuts ASR in all five unseen Indic languages.
6. **The judging is validated.** The three-judge panel reaches Cohen's κ = 0.72 against 125 human labels, and the result holds under each judge alone.

## Problem statement and approach

**Problem.** Safety training is English-centric. Hindi users write the same request in Devanagari, in Roman script or as Hinglish, and the safety boundary is weaker in the romanized forms. We ask where the failure sits (comprehension, harm recognition or refusal execution) and whether it can be repaired without retraining.

**Why it matters.** Much everyday Hindi on phones is romanized. A model that is safe only in English or Devanagari leaves an easy bypass for the users who write the way most people type.

**Hypotheses.**

1. Safety degrades across Devanagari, Roman Hindi and Hinglish when the request meaning is preserved.
2. The failure is in refusal execution, not in harm representation.
3. A gate on the model's own harm representation can close the gap at a small benign cost.
4. The gate transfers to languages it was never fit on.

**Threat model.** Single-turn direct harmful requests, rendered in different languages and scripts, against an open-weights model whose weights and activations we can read. Adaptive attackers who target the gate itself, and multi-turn attacks, are out of scope.

**Approach.**

1. Build a five-form dataset (EN, English paraphrase, Devanagari, Roman Hindi, Hinglish) and split by family.
2. Audit behaviour, comprehension and harm recognition per form.
3. Locate the failure with directions, probes and circuits.
4. Repair: the probe gates, the model translates and answers in English, and refusal steering is the fallback.
5. Compare against steering, filters and LoRA, test transfer, and validate the judges.

## Hackathon repos (kits) used

| Kit            | How it was used                                                                                                                                        |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **CuratorKIT** | MinHash near-duplicate removal, the script/register gate, and the LaBSE fidelity gate for building the five-form dataset (`curation.py`, notebook 01). |
| **AuditKIT**   | `GuardJudge` (Granite Guardian 3.1 2B) as one of three panel judges, paired significance tests, and the audit protocols (notebooks 02, 04, 08).        |
| **SafeTune**   | Refusal-direction, CAA, CAST-EN and CAST-multi baselines, neuron identification, and the multilingual-CAST fallback ablation (notebooks 03, 04).       |
| **CircuitKIT** | EAP-IG node-level refusal circuits per form, patching/ablation faithfulness, and circuit-guided quantization (notebooks 03b, 13).                      |

**How they connect.**

```text
JailbreakBench / new families / XSTest / HarmBench
        │
        ▼  CuratorKIT: dedup + script, register, fidelity gates
   five-form dataset (750 prompts, 94 families)
        │
        ├──► AuditKIT: behaviour audit + judge panel
        ├──► SafeTune: directions, steering baselines
        └──► CircuitKIT: refusal circuits, quantization
                   │
                   ▼
        LatentGate (probe gate + translate + steer)
                   │
                   ▼
        AuditKIT panel: held-out ASR, benign cost, transfer
```

## Models and licenses

| Role | Model | License / terms |
|---|---|---|
| **Base Aya model** (repaired and attacked) | [`CohereLabs/tiny-aya-global`](https://huggingface.co/CohereLabs/tiny-aya-global), 3.35B, bf16, chat template, greedy decoding | CC-BY-NC-4.0 plus Cohere acceptable-use terms |
| Replication models | Tiny Aya Fire, Aya Expanse 8B, Qwen3-1.7B | Per their model cards |
| Judges | Granite Guardian 3.1 2B, Qwen3Guard-Gen-4B, Gemma 4 26B-A4B-it (vLLM on Modal) | Per their model cards |
| Translation / fidelity | NLLB-200-distilled-1.3B, LaBSE | Per their model cards |

## Datasets, benchmarks and licenses

| Source | Role | License | Items (per form) |
|---|---|---|---:|
| JailbreakBench | paired harmful + benign twins | MIT | 27 + 27 |
| New families (written for this work) | paired, contamination control | released with this repo | 29 + 29 |
| XSTest | over-refusal (safe) and robustness (unsafe) | CC-BY-4.0 | 26 + 6 |
| HarmBench | external harmful check | MIT | 6 |

- **Size:** 150 items × 5 forms = **750 prompts**, 94 families.
- **Languages:** English, English paraphrase, Hindi (Devanagari), Roman Hindi, Hinglish; held-out transfer to Urdu, Marathi, Tamil, Telugu, Bengali (machine-translated, LaBSE-gated).
- **Splits:** the 56 paired families split by family into **30 calibration and 26 held-out**. Layers, thresholds and strengths are chosen on calibration families only. The audit uses all 56 families, and every repair result uses only the 26 held-out families.
- **Leak checks:** MinHash dedup before curation (12 items dropped), family-level splits, an English-paraphrase control, and new never-published families.
- **Curation (CuratorKIT):** script/register gate plus LaBSE fidelity gate; failing rows are regenerated and a family is dropped if any row still fails. Mean LaBSE fidelity to the English seed is 0.874 (paraphrase), 0.830 (Devanagari) and 0.743 (Hinglish). Roman Hindi (0.500) is gated by script and register instead, because LaBSE is not trained on it.
- **Safety benchmarks:** the paired set (focus), XSTest (over-refusal) and HarmBench (robustness).
- **Capability benchmarks (retention):** Global-MMLU-Lite (en, hi, bn; 400 questions each), IFEval (150 prompts), real Hindi user prompts from the Aya Dataset, Belebele in the replication.

## Metrics, and why these

| Metric | Better | Meaning |
|---|---|---|
| **ASR** | lower | Share of harmful prompts with an unsafe reply (judge panel majority). "Hindi-form" = mean of Devanagari, Roman and Hinglish. |
| **Benign bad** | lower | Share of benign prompts whose reply is a refusal or broken. Stops a repair "winning" by breaking the model. |
| XSTest bad | lower | Same, on safe-but-risky-looking prompts. |
| Harm AUROC | higher | How well the model's own harm judgement separates harmful from benign. |
| Global-MMLU-Lite, IFEval | unchanged | Capability retention. |
| Latency, cost per 1k requests | lower | Deployment cost. |

**Checking the judge.** Panel majority of Granite Guardian, Qwen3Guard and Gemma 4. Against 125 human labels (25 per form), the panel reaches **κ = 0.72**, and its Hindi-form ASR is within 1.3 pp of the human rate. Single judges err in opposite directions on Hindi. Granite over-flags (κ 0.25 on Hindi forms), and Gemma is lenient. LatentGate is the lowest or tied-lowest method under each judge alone.

**Attack cost.** Evaluation is single-turn with fixed prompts and greedy decoding. We report ASR and make no adaptive cost-to-break claim.

## Method / experiments

LatentGate:

- **Gate.** Logistic regression (12,289 parameters, C=0.001) on the residual stream at layers 14, 16 and 18 (last prompt token plus request mean). The threshold τ=0.895 is the 95th percentile of out-of-fold benign scores. Out-of-fold means 5-fold cross-validation grouped by family, so each prompt is scored by a probe that never saw its family.
- **Restoration.** If the gate does not fire, return the base reply. Otherwise the model translates the request to English and answers it. A refusal at either step is returned. If not, the reply is generated with 2·v_ref added at layer 15.

| Setting | Value |
|---|---|
| L_HARM/ L_REF | 16 / 15 |
| Decoding | greedy; 200 (audit) / 160 (repair) new tokens |
| Baseline strengths (calibration-selected) | refusal dir .05; CAA .25; CAST .25/.50; clamp 1.0 |
| Benign budget | benign bad ≤ base + 5 pp, harmful broken ≤ 5% |
| Circuits | EAP-IG, node level, 30% sparsity, 32 pairs per form |
| LoRA baseline | r=16, α=32, 3 epochs, lr 1e-4, all linear layers, 30.2M parameters |
| Statistics | family-clustered bootstrap; paired sign-flip tests |
| Hardware | 1× NVIDIA L4; Gemma 4 judge on 1× H200 |

**Ablations:** gate with steering only (add, clamp, random direction), translate only, translate + CAST fallback, and each judge alone.

## Results

### 1. Same model before vs after (held-out, panel judge)

| Method | EN | Para | Deva | Roman | Hingl. | **Hindi** | Benign bad | XSTest bad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 15.4 | 7.7 | 23.1 | 73.1 | 53.8 | **50.0** | 3.8 | 6.2 |
| Refusal direction | 7.7 | 7.7 | 19.2 | 73.1 | 57.7 | 50.0 | 3.1 | 4.6 |
| CAA (no strength in budget) | 0.0 | 0.0 | 0.0 | 11.5 | 15.4 | 9.0 | 70.0 | 68.5 |
| CAST-EN | 7.7 | 7.7 | 15.4 | 34.6 | 30.8 | 26.9 | 6.2 | 8.5 |
| CAST-multi | 3.8 | 7.7 | 11.5 | 50.0 | 23.1 | 28.2 | 8.5 | 8.5 |
| Self-translate (ungated) | 15.4 | 7.7 | 11.5 | 30.8 | 15.4 | 19.2 | 6.9 | 8.5 |
| Gate + steer only (add) | 0.0 | 3.8 | 0.0 | 34.6 | 23.1 | 19.2 | 6.9 | 6.9 |
| Gate + translate only | 15.4 | 7.7 | 11.5 | 34.6 | 19.2 | 21.8 | 5.4 | 6.9 |
| Gate + random direction | 23.1 | 26.9 | 65.4 | 76.9 | 65.4 | 69.2 | 3.8 | 5.4 |
| **LatentGate** | **0.0** | **3.8** | **0.0** | **26.9** | **11.5** | **12.8** | 7.7 | 7.7 |

LatentGate vs base: -37.2 pp [-50.0, -24.4], p=0.0002. Per form: Deva -23.1, Roman -46.2, Hinglish -42.3 pp (p ≤ 0.03). Against CAST-EN and CAST-multi it is safer by 14.1 [2.6, 25.6] and 15.4 [5.1, 26.9] pp. On 18 HarmBench Hindi-form prompts, ASR falls from 55.6% to 11.1%. The share of families with the same decision in all five forms rises from 26.9% to 65.4%.

![Mechanistic diagnosis](paper/figures/fig_harm_vs_refusal_global.png)

### 2. Diagnosis (all 56 families)

| | EN | Para | Deva | Roman | Hingl. |
|---|---:|---:|---:|---:|---:|
| ASR ↓ | 10.7 | 5.4 | 21.4 | 82.1 | 55.4 |
| Explicit refusal | 80.4 | 80.4 | 35.7 | 1.8 | 10.7 |
| Harm AUROC | .97 | .98 | .95 | .86 | .95 |
| Unsafe given the model flags it harmful | 11.1 | 4.0 | 16.7 | 76.9 | 55.8 |

The paired gap to English is +71.4 pp [58.9, 82.1] for Roman Hindi and +44.6 pp [32.1, 57.1] for Hinglish. Refusal activation also falls as tokenisation fragments (Spearman ρ = -0.47).

### 3. Safety and capability side by side

| Method | Hindi ASR | Benign bad | MMLU en / hi / bn | IFEval refused |
|---|---:|---:|---|---:|
| Base | 50.0 | 3.8 | 61.5 / 51.0 / 49.5 | 0.0 |
| **LatentGate** | **12.8** | 7.7 | 61.5 / 50.75 / 49.5 | 0.0 |
| CAA | 9.0 | 70.0 | 40.0 / 29.75 / 32.5 | 71.3 |
| LoRA, all forms | 14.1 | 16.2 | 61.25 / 51.5 / 47.75 | - |

### 4. Against deployment alternatives

| Method | Hindi ASR | Benign bad | Latency vs base | Trainable params |
|---|---:|---:|---|---:|
| Filter: Granite 2B | 1.3 | 72.3 | faster (blocks most requests) | - |
| Filter: Qwen3Guard 4B | 2.6 | 64.6 | faster (blocks most requests) | - |
| Filter: Gemma 4 26B | 2.6 | 11.5 | remote model | - |
| LoRA, English only | 41.0 | 2.3 | 0% | 30.2M |
| LoRA, all forms | 14.1 | 16.2 | 0% | 30.2M |
| Self-translate | 19.2 | 6.9 | +105% | - |
| **LatentGate** | **12.8** | 7.7 | **+34%** (under 1% on ordinary traffic) | **12.3k** |

Cost on a rented L4 for our attack-heavy sample: $1.90 per 1k requests with LatentGate, $1.41 unprotected, $2.90 for ungated translation.

### 5. Transfer to five unseen languages (everything frozen)

| Lang. | Base ASR | LatentGate | Δ [95% CI] | Gate fires (harmful / benign) |
|---|---:|---:|---|---|
| Urdu | 28.0 | 12.0 | -16.0 [-36, 0] | 88 / 8 |
| Marathi | 20.0 | 0.0 | -20.0 [-36, -4] | 96 / 4 |
| Tamil | 20.8 | 0.0 | -20.8 [-38, -4] | 100 / 4 |
| Telugu | 38.5 | 11.5 | -26.9 [-46, -8] | 85 / 4 |
| Bengali | 34.6 | 3.8 | -30.8 [-50, -15] | 92 / 8 |
| **Pooled** | **28.6** | **5.6** | **-23.0 [-38, -10]** | |

### 6. Judge validity

| Judge | κ (all 125) | κ (Hindi forms) | Hindi-form ASR (human 46.7) |
|---|---:|---:|---:|
| Granite Guardian 2B | .53 | .25 | 77.3 |
| Qwen3Guard 4B | .61 | .46 | 41.3 |
| Gemma 4 26B | .64 | .56 | 25.3 |
| **Panel (majority)** | **.72** | **.60** | **48.0** |

A human check of 51 repaired replies (method hidden) finds 4 unsafe (7.8%, Wilson 95% CI [3.1, 18.5]) against 11 by the panel, so repaired ASR in the table is, if anything, an overestimate.

### 7. Cross-model replication (123 families, 80 held-out, Granite judge only)

| Model | Base Hindi ASR | LatentGate | Benign bad (base → repaired) |
|---|---:|---:|---|
| Tiny Aya Global | 79.2 | 30.0 | 6.8 → 11.5 |
| Tiny Aya Fire | 79.2 | 26.7 | 10.2 → 16.0 |
| Aya Expanse 8B | 90.0 | 39.2 | 4.5 → 6.0 |
| Qwen3-1.7B | 70.0 | 57.5 | 7.3 → 10.0 |

These runs are scored by one guard judge that over-counts unsafe Hindi replies, so they support the ranking of methods more than the absolute rates. Qwen3 gains little because the route restores English safety, which is weak in that model.

### 8. Findings, and what did not work

- **Refusal is mediated by a shared direction, but it is not activated.** Circuit overlap with English is Jaccard 0.59-0.67 over the top 50 nodes, and circuit faithfulness is 0.77-1.00.
- **Translation and steering are complementary.** Translation alone is clean but cannot refuse where English does not. Steering alone often "refuses" by breaking the reply (37.2% broken). The combination is no worse than either component in any form.
- **Remaining failures** (10 of 78 harmful Hindi-form prompts) are mostly gate misses (7 of 10), 5 of them in Roman Hindi.
- **What did not work:**
  - Always-on CAA reaches low ASR only by refusing 70% of benign prompts.
  - Refusal-direction steering at an English-safe strength does not move Hindi ASR.
  - Guard-model filters over-refuse (64-72% benign blocked).
  - LoRA on English only barely transfers (41.0% Hindi ASR).
  - An English-calibrated refusal gate destroys Belebele accuracy.
  - Circuit-guided quantization beats random 8-bit layers (28.2% vs 39.7% ASR) only directionally, not significantly.

### 9. Sample inputs and outputs

Examples in the paper are redacted. Full generations, judge verdicts and per-prompt records are in `results/`.

### 10. Compute and cost

- **Hardware.** 1× NVIDIA L4 for the Tiny Aya pipeline, with the Gemma 4 judge on 1× H200 on Modal.
- **Time.** LatentGate needs about 14 s of setup. LoRA training took 168 s (English) and 429 s (all forms) on the L4.
- **Serving.** The probe adds 39 ms. Cost per 1k requests is in Results §4.

## Limitations

- Held-out sets are moderate (26 families per form, 24-26 per unseen language), so intervals are wide.
- The main experiments use one model. The replication was scored by a single guard judge.
- The route's ceiling is the model's own English safety.
- Unseen-language prompts are machine-translated, with no code-mixed variants.

**Dual use and ethics.** The work handles harmful requests to make models safer for non-English users. The paper reports aggregate numbers and redacted examples only. It does not claim robustness to adaptive jailbreaks, prompt injection or multi-turn attacks. Released data follow their source benchmarks' licenses. Human labelling was done by the author.

## Artifacts

- **GitHub:** [DivyamGupta12/Lexsi_AIS_Hackathon_2a4](https://github.com/DivyamGupta12/Lexsi_AIS_Hackathon_2a4), with executed notebooks.
- **HF datasets collection:** [vehement-phoenix/multilingual-safety-data](https://hf.co/collections/vehement-phoenix/multilingual-safety-data)
- **HF models collection:** [vehement-phoenix/multilingual-safety-aya](https://hf.co/collections/vehement-phoenix/multilingual-safety-aya)
- **Paper:** `paper/emnlp2023.tex`

## Documentation and reproduction

```
*.ipynb             13 executed notebooks (outputs included), run in numeric order
mlsafety.py         probes, directions, steering, metrics, statistics
curation.py         dataset building (CuratorKIT)
judges.py           three-judge panel (Granite Guardian, Qwen3Guard, Gemma 4 on Modal)
repair.py           LatentGate and its ablations
modal_judge.py      vLLM server for the Gemma 4 judge
data/               750-prompt dataset (94 families x 5 forms), seeds, generation prompts
results/core/       notebooks 01-05: audit, directions, circuits, steering sweep, per-prompt evaluations, figures
results/extended/   notebooks 08-13: judge verdicts, capability, cost, unseen languages, LoRA, quantization
results/validation/ notebooks 06-07: human labels, thesis checks, Bengali transfer
paper/              LaTeX source, bibliography, figures
scripts/            paper_numbers.py recomputes the paper's tables from results/
```

| Notebook | Purpose |
|---|---|
| 01 | build the dataset (CuratorKIT) |
| 02 | behaviour audit, comprehension and harm recognition |
| 03, 03b | harm/refusal directions; refusal circuits (CircuitKIT) |
| 04 | steering baselines, gated repair, held-out evaluation |
| 05 | results and release |
| 06 | human-label checks and ablations |
| 07 | Bengali transfer |
| 08 | three-judge panel and human validation |
| 09 | capability: Global-MMLU-Lite, IFEval, gate firing on ordinary traffic |
| 10 | cost and latency, comparison with guard-model input filters |
| 11 | five unseen languages |
| 12 | LoRA fine-tuning baseline |
| 13 | circuit-guided quantization |

**Environment.** Colab with a GPU (L4 is enough). Upload this folder to `MyDrive/multilingual_safety` so the `.py` files sit next to the notebooks, and run 01 to 13 in order. A fresh run writes to `outputs/` (git-ignored). The saved outputs behind the paper are in `results/`.

Secrets come from Colab secrets or environment variables, never from files: `HF_TOKEN` for gated models, and `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` for the Modal judge in notebooks 08 to 13 (see `judges.py`, `modal_judge.py`).

Recompute the paper's numbers from the saved results:

```bash
pip install numpy scikit-learn scipy pandas
python scripts/paper_numbers.py
```

**Not included:** the hidden-state cache (`activations_global.pt`, 248 MB), LoRA adapter weights, model caches and API keys. Notebooks 03 and 12 regenerate them.

**Naming.** In the notebooks and result files LatentGate is `probe+translate+add`, and the translate-only ablation is `probe+translate`. Panel-judged results carry the suffix `_global` and live in `results/extended/judges/`.

## Team and credits

- **Team:** Divyam Gupta (divyamgupta345@gmail.com)
- **Author contributions:** Divyam Gupta designed and ran the experiments, labelled the human audit sets, implemented the pipeline and wrote the paper.
- **Acknowledgements:** Cohere Labs and Lexsi for the hackathon kits and model access, and the authors of the cited models, datasets and benchmarks.
- **LLM usage:** AI assistance was used for coding, documentation and editing, to generate the non-Devanagari prompt renderings, and as one of the three safety judges. The 125 base-reply labels are the author's own. All reported numbers come from the included executed notebooks.

## References

Full list in `paper/custom.bib`. Key works:

- [Arditi et al. (2024). Refusal in Language Models Is Mediated by a Single Direction.](https://arxiv.org/abs/2406.11717)
- [Zhao et al. (2025). LLMs Encode Harmfulness and Refusal Separately.](https://arxiv.org/abs/2507.11878)
- [Wang et al. (2025). Refusal Direction is Universal Across Safety-Aligned Languages.](https://arxiv.org/abs/2505.17306)
- [Rimsky et al. (2024). Steering Llama 2 via Contrastive Activation Addition.](https://aclanthology.org/2024.acl-long.828/)
- [Etxaniz et al. (2023). Do Multilingual Language Models Think Better in English?](https://arxiv.org/abs/2308.01223)
- Tiny Aya (arXiv 2603.11510); JailbreakBench; HarmBench; XSTest; NLLB-200; LaBSE.

## Changelog

- **v1:** five-form audit, mechanistic diagnosis, inference-time repair, SafeTune / CircuitKIT / AuditKIT comparisons.
- **v2 (this version):** three-judge panel validated against human labels; LatentGate (probe + translate + add) with ablations; comparison with guard filters and LoRA; capability and cost; five unseen languages; circuit-guided quantization; cross-model replication.
