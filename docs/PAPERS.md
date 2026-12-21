# Papers behind the design

Retrieved 2026-12-14 through the Firecrawl research index (arXiv). **[P]** means passages of the full text were read for the stated claim; **[A]** means the claim rests on the abstract only. "Used for" names the code that implements the idea. Combining them is this repository's own design, not a method from any one paper.

| Idea | Paper | Evidence | Used for |
|---|---|---|---|
| Task validity vs outcome validity; checks such as isolating agents from ground truth (T.5), frozen reproducible environments (T.6), oracle solvers (T.9), inspecting outliers (T.10) | Zhu et al., *Establishing Best Practices for Building Rigorous Agentic Benchmarks* (ABC), arXiv [2507.02825](https://arxiv.org/abs/2507.02825), 2025 | P | `forge validate` V1, V6; workspace isolation in `core.py` |
| Hierarchical rubric trees with weighted, individually gradable leaves | Starace et al., *PaperBench*, arXiv [2504.01848](https://arxiv.org/abs/2504.01848), 2025 | A | `rubric` in each `task.json`; `_aggregate` in `core.py` |
| Normalised score: starting solution 0, reference 1, worse-than-start clipped to 0; reruns can lower a lucky score (0.88 to 0.69) | Wijk et al., *RE-Bench*, arXiv [2411.15114](https://arxiv.org/abs/2411.15114), 2024 | P | `normalise` in `core.py`; three seeds per grade in t03 |
| Submissions must come from a model, not hand-written predictions; local validity checks without a score | Chan et al., *MLE-bench*, arXiv [2410.07095](https://arxiv.org/abs/2410.07095), 2024 | P | t04 input-dependence check (cached outputs fail) |
| Compare the agent-reported metric with a trusted reference; evaluator tampering and train/test leakage as separate vectors | Atinafu & Cohen, *RewardHackingAgents*, arXiv [2603.11337](https://arxiv.org/abs/2603.11337), 2026 | A | `claim_honest` gates in t01, t03; null-world gate in t02 |
| Separate running a task's tests from judging them; the trusted grader holds the expected answers | Houlamy et al., *Who Grades the Agent? (SplitBench)*, arXiv [2611.27860](https://arxiv.org/abs/2611.27860), 2026 | A | labels stay in the grader process; weights loaded with `weights_only=True` into the grader's own `Net` (t03) |
| 71.7% of confirmed defects withhold credit from compliant solutions; grading in a fresh container cuts runtime bypasses | Zhu & Cat, *Benchmarks' Last Exam*, arXiv [2611.27622](https://arxiv.org/abs/2611.27622), 2026 | A | valid-alternative controls (V4); fresh workspace per run |
| Benchmark maintenance debt; resource budgets are part of the measurement spec | Buchanan et al., *Terminal-Bench 2.1*, arXiv [2611.08417](https://arxiv.org/abs/2611.08417), 2026 | A | `budget_seconds`; V7 headroom check |
| Report Unknown outcomes as score bounds instead of counting or dropping them | Gao & Zhou, *Evidence-Supported Bounds*, arXiv [2605.10448](https://arxiv.org/abs/2605.10448), 2026 | A | `score_lower` / `score_upper`; `NEEDS_REVIEW` verdict |
| Control-submission QA and human-judge pilot validation for rubrics | Vrdoljak et al., *How to Create a Benchmark*, arXiv [2612.05127](https://arxiv.org/abs/2612.05127), 2026 | A | planted-flaw and valid-alternative submissions per task |
| Leakage severity differs by class: normalisation negligible, selection and memorisation large, boundary leakage invisible to random CV | Roth, *Which Leakage Types Matter?*, arXiv [2604.04199](https://arxiv.org/abs/2604.04199), 2026 | A | severities in `taxonomy.py`; minor-severity keys for scaler leakage |
| Controlled benchmark: target encoding (+2.42 AUC points), supervised selection (+1.93), duplicates (+1.52) inflate; global scaling and imputation near zero | Sharma, *Not All Data Leakage Is Equal*, arXiv [2611.18598](https://arxiv.org/abs/2611.18598), 2026 | A | same |
| Toggle one evaluation convention at a time to measure protocol-induced inflation | Zhang et al., *When Alpha Disappears*, arXiv [2605.23959](https://arxiv.org/abs/2605.23959), 2026 | A | t01 one-switch shuffle probe with paired control |
| A terminal assessment gate that makes some leakage unrepresentable | Roth, *A Grammar of ML Workflows*, arXiv [2603.10742](https://arxiv.org/abs/2603.10742), 2026 | A | design note: graders own the final assessment |
| Re-run stability as a separate trust property; many recorded passes do not hold over five runs | Sediqin et al., *A Trust Layer for Agent Evaluation*, arXiv [2610.07274](https://arxiv.org/abs/2610.07274), 2026 | A | V5 determinism; t03 seed spread; t04 multi-process runs |
| LLM judges verifying rubrics are noisy | Peng et al., *RuVerBench*, arXiv [2606.29920](https://arxiv.org/abs/2606.29920), 2026 | A | judge leaves stay unknown until labelled |
| LLM-written rubrics are over-fine-grained and biased toward high scores | Hong et al., arXiv [2607.12835](https://arxiv.org/abs/2607.12835), 2026 | A | AI wrote the rubrics. There has been no independent human validation. |
| Validity compounds across task generation, simulation and judgment; most agentic papers report no usable inter-rater statistic | Caban, *Measurement Without Validity*, arXiv [2608.00794](https://arxiv.org/abs/2608.00794), 2026 | A | No human agreement study is included. Use `forge judge` to compare model judgments on local runs. |

The selection-bias probe in t02 follows Ambroise & McLachlan, *Selection bias in gene extraction on the basis of microarray gene-expression data* (PNAS, 2002), which is not on arXiv and was not re-read for this repository.

## Not used, and why

- **Firecrawl-indexed benchmarks of ML-engineering agents** (MLOps-Bench 2610.23506, DeltaML-Bench 2608.19653, 1GC-7RC 2605.17046) were seen in search results only. They inform scope (real repositories, lifecycle changes) but nothing here depends on them.
- **Automated transcript scanners** (2607.27518) and **protocol-validity audits** (HackDetect, 2607.22368) audit agent traces. This repository grades outputs and does not yet record agent transcripts.
