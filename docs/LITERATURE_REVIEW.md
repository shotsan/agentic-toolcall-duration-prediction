# Literature review

Scope: work that bears on estimating, before it runs, how long an agent's tool call (a shell command) will take, so that an LLM serving system can decide whether to keep the agent's KV cache on the GPU.

Method: searches on arXiv, ACM/IEEE/USENIX/PMLR proceedings, and project pages, run on Dec 1-3, 2026. Numbers below come from abstracts and the pages linked in `paper/refs.bib`. Items marked **[verify]** need a full-text read before the paper cites a specific figure from them.

Eight sections follow. Section 9 states the gap and Section 10 maps each section to the paper.

---

## 1. LLM serving foundations

**PagedAttention / vLLM** (Kwon et al., SOSP 2023, arXiv 2309.06180). Treats the KV cache like paged virtual memory. Reports 2-4x throughput over FasterTransformer and Orca at the same latency. Our work builds on its block-level cache and its eviction policy, which frees a finished request's blocks when other requests are waiting.

**SGLang / RadixAttention** (Zheng et al., NeurIPS 2024, arXiv 2312.07104). Keeps KV tensors in a radix tree so requests with a shared prefix reuse them. Agent turns share a growing prefix, so this is the reuse that pinning protects.

**Preble** (Srivatsa et al., arXiv 2407.00023). A distributed scheduler for prompt sharing. Reports 1.5x-14.5x lower average latency and 2x-10x lower p99 than the state of the art on 2-8 GPUs. It schedules on prefix sharing and load, not on tool time.

**Parrot** (Lin et al., OSDI 2024, arXiv 2405.19888). "Semantic variables" expose application-level data flow between LLM requests to the service. It addresses chains of LLM calls, not external tool time.

## 2. Serving agents and LLM interceptions

**InferCept / APIServe** (Abhyankar et al., ICML 2024, arXiv 2402.01869). First framework aimed at augmented LLMs whose generation is intercepted by an external call. It picks, per interception, between preserving, discarding and swapping the context. Reports 1.6x-2x throughput and 2x more requests per second than prior systems. It needs an estimate of the call duration to choose; this is the quantity our study estimates.

**Autellix** (arXiv 2502.13965). Treats an agent program as the scheduling unit. Prioritizes and preempts calls using the program's previously completed calls. Complements per-call duration estimates with program-level context.

**Continuum** (arXiv 2511.02230). Pins the KV cache for a time-to-live (TTL) when a request ends in a tool call, and combines this with program-level FCFS. Its duration estimate for a bash call is the mean of past durations for the same first word of the command. The released code (`vllm/v1/core/estimate_with_func.py`) keeps a running mean per first word and pins for a fixed 2.0 s when that mean is at most 2 s. Evaluated on SWE-bench Verified with mini-swe-agent. This is the baseline in our study.

**Recent KV-retention work for agents (2025-2026)**, detailed in README section 5: TokenCake (2510.18586, temporal offload during calls plus spatial partitioning); MORI (2606.00866, ranks programs by idleness to tier KV between HBM and DRAM); Adaptive KV Retention at Human-Approval Timescales (2608.30830, minutes-to-hours pauses; abstract reports retention can cut active-serving goodput by 41% and eviction can raise resume latency about 10x); CacheWise (2606.16824, coding-agent workload characterization and eviction); PBKV (2605.06472, predicts which agent invocations come next); Characterizing Coding Agent Workloads (2606.30560, names semantic-aware tool-latency prediction as an open opportunity); Ask the Tool, Don't Guess (2609.18849, reads live tool progress instead of predicting before the call); AgentServeSim (2606.09613, a hardware-aware simulator for multi-turn agent serving, which models tool-induced gaps).

**What the group says about duration.** Every system above either assumes a duration, uses a per-name average, measures idleness while it happens, or reads progress mid-call. None estimates duration from the work in the command before the call starts.

## 2b. How prior systems estimate tool-call duration, and what they report

Read from the full texts (Dec 12, 2026). The ordering of signals follows Liu et al. (Ask the Tool, Don't Guess, 2609.18849, Table 1).

| Signal | Systems | How the duration is obtained | Reported result |
|---|---|---|---|
| Fixed timeout | Anthropic prompt-cache TTL (5 min / 1 h), CachedAttention, SGLang; Continuum public fork | A constant | Choi and Joshi (2608.30830) note that Continuum's public fork omits the paper's estimator and ships a 2 s pin TTL. |
| Elapsed time | InferCept (2402.01869) | Offline profiling per augmentation type; for variable or unprofiled calls, T = now - call start | 93% of an oracle's performance on a mixed workload. |
| Per-tool / per-API history | Continuum (2511.02230), LAMPS (Shahout et al., NeurIPS 2025, 2410.18248), TokenCake (EuroSys 2027, 2510.18586) | Empirical distribution or mean per tool (Continuum); per API type (LAMPS); exponentially weighted moving average, blended with a user-declared value (TokenCake) | Liu et al.: Continuum asks for about a hundred past calls per tool before trusting its distribution. |
| Argument history | CacheWise (2606.16824) | Distribution of durations of calls with similar (tool_name, tool_args), clustered | Moving from a global mean through tool-name-only to 100 argument clusters lowers evictions and session completion time, up to 19%. |
| Declared duration | TokenCake, Mooncake, TensorRT-LLM retention config, vLLM | Caller states it before the call | Fixed before the call; corrected only when it returns (Liu et al.). |
| Engine observation, no per-call prediction | MORI (2606.00866), ThunderAgent (2602.13692), Observation-not-Prediction (2606.01839) | Program idleness, phase markers, occupancy | MORI: heavy-tailed calls are rarely pinned under Continuum's rule. ThunderAgent: unpredictable tools cause thrashing and stranded KV memory in Continuum through incorrect TTL estimates. |
| Live progress | Ask the Tool, Don't Guess (2609.18849) | Progress the running tool reports | Median ETA deviation at 50% of a call about a fifth of duration vs a third for the best history predictor; at 90%, under 10% vs 80%. Pooled-environment history is an order of magnitude worse near the end than matching history. |

**Characterization studies of durations**
- TraceLab (Zhu et al., 2606.30560): Claude Code's Bash calls run from milliseconds to minutes with a median below one second. Calls under 1 s are 70% of calls and under 1% of tool time; calls over 1 min are 4.9% of calls and 92% of tool time. The study concludes tool type alone is insufficient and recommends using the semantics of the requested operation.
- MORI's trace analysis of 11.4k TraceLab sessions and 391 AgentX sessions: a shell command may finish in hundreds of milliseconds, while a pytest may run for minutes.

**Common thread.** Every pre-call estimator above reads the tool's name, its arguments as text, its history, a declared value, or the engine's state. None reads the work the command will do. That is the gap this paper addresses.

## 3. Predicting LLM request length for scheduling

A parallel literature predicts the output length of a request so shortest-job-first can avoid head-of-line blocking.

- **Response Length Perception** (Zheng et al., NeurIPS 2023, arXiv 2305.13144): the LLM predicts its own response length; similar-length queries are batched.
- **Learning to Rank** (Fu et al., NeurIPS 2024, arXiv 2408.15792): the scheduler needs the order of lengths, not the values.
- **ELIS** (arXiv 2505.09142): iterative scheduling with a response-length predictor.
- **PARS** (arXiv 2510.03243): pairwise learning to rank on prompts.
- **Uncertainty-aware length prediction** (arXiv 2604.00499): predicts a distribution instead of a point, for SJF.
- **Clairvoyant** (arXiv 2606.07248): 19 lexical features and XGBoost; the abstract reports over 95% of the ranking fidelity of fine-tuned transformers.

Relevance: these show that ranking quality is often what the scheduler needs. We therefore report Spearman rank correlation alongside the raw values. All of them train a model on labeled history. Our six predictors do not train anything.

## 4. Runtime and duration prediction in schedulers

**Backfilling with system-generated predictions** (Tsafrir, Etsion, Feitelson, IEEE TPDS 2007). User-supplied runtime estimates in parallel job schedulers are inaccurate; predictions built from the user's recent jobs do better for backfilling. Our baseline (Continuum's per-first-word history) is the same kind of predictor: history keyed by a label.

**The dynamics of backfilling** (Tsafrir and Feitelson, IISWC 2006). Shows that artificially inflated estimates help by acting as a scheduling technique and are a poor model of real estimation error. Useful when we argue that estimate error and scheduling benefit should be studied separately.

**Algorithms with predictions** (Mitzenmacher and Vassilvitskii, CACM 2022, arXiv 2006.09123). Frames algorithms that do well when predictions are good and fall back to prediction-free guarantees when they are bad. Continuum's TTL, which bounds the cost of a wrong estimate, follows this pattern.

**Scheduling with predictions and the price of misprediction** (Mitzenmacher, ITCS 2020, arXiv 1902.00732). Derives queueing performance when service times are predicted. Gives the formal reason a service-time estimate matters to a scheduler.

**ATLAS** (ICLR 2026): an Alibaba dataset and benchmark for learning-augmented scheduling. **Leakage-Safe Grid Job Runtime Prediction** (arXiv 2609.13701): evaluation hygiene for runtime predictors, which our leave-one-out baseline follows. **[verify both]**

Common to this literature: the predictors are trained on job metadata (user, queue, requested resources). A shell command has none of that metadata. Its work has to be read from the command and the files it touches.

## 5. Predicting program execution time

### 5.1 Worst-case execution time (WCET)
**Wilhelm et al., "The worst-case execution-time problem" (ACM TECS 2008).** Surveys static timing analysis: control-flow analysis, loop bounds, and a micro-architectural model (caches, pipelines, branch prediction) that yields an upper bound. The survey states the problem is hard when the processor has caches, pipelines and speculation. Our method 6 is a WCET-style bound; it inherits the difficulty that a safe bound can be far above typical time.

### 5.2 Basic-block throughput models
- **llvm-mca** (LLVM): analytical throughput from the scheduling model.
- **Ithemal** (Mendis et al., ICML 2019, arXiv 1808.07412): hierarchical LSTM; reports under half the error of llvm-mca and IACA.
- **uiCA** (Abel and Reineke, ICS 2022, arXiv 2107.14210): simulates the front-end and back-end of recent Intel cores; the abstract says existing models' average error against hardware was 9%-36%.
- **GRANITE** (Sykora et al., IISWC 2022, arXiv 2210.03894): graph neural network across microarchitectures.
- **Facile** (Abel et al., arXiv 2310.13212): fast, accurate, interpretable analytical model.
- **Palmed** (Derumigny et al., CGO 2022, arXiv 2012.11473): derives a port mapping from microbenchmarks; reports sub-10% error on Skylake.

Relevance: these predict steady-state loops of a few instructions. A tool call is millions to billions of instructions across interpreter start-up, I/O and system calls. We use them as the lower layer of the cycle model, not as the end-to-end predictor.

### 5.3 Whole-program learned predictors
- **Regression Language Models for Code** (Akhauri et al., arXiv 2509.26476): one text-to-number model predicts memory footprint, Triton kernel latency, and model accuracy and speed.
- **SURGE** (Lyu et al., arXiv 2502.11167): tests whether LLMs can serve as surrogate code executors.
- **CodeComplex** (Baik et al., arXiv 2401.08719): 4,900 Java and 4,900 Python programs labeled with worst-case time complexity (seven classes). **BigO(Bench)** (arXiv 2503.15242): complexity labels plus measured runtime across input sizes for 3,105 problems.

Relevance: CodeComplex gives the label space our method 3 (complexity class) uses. These approaches predict from text with trained models and on self-contained programs. SWE-bench commands depend on a repository, its installed packages and its tests, and they are shell pipelines more often than single programs.

## 6. Instruction-level work measurement and simulation

**Valgrind and Cachegrind** (Nethercote and Seward, PLDI 2007). Dynamic binary instrumentation on a synthetic CPU. Cachegrind counts instructions (Ir), simulates cache misses and simulates branch outcomes. Our method 4 builds on it: `est_cycles = Ir + 100*LLmiss + 15*mispredicts`, divided by the measured clock. The cycle weights are a standard first-order model, not fitted.

**Pin** (Luk et al., PLDI 2005): dynamic instrumentation by run-time compilation; the basis of many tools used to produce traces for ChampSim and similar simulators.

**Simulators and their accuracy.** Sniper's interval simulation (Carlson et al., SC 2011) trades detail for speed. Validation papers (Akram and Sawalha, IEEE Access 2019 survey; PMBS 2019 gem5 x86 validation) measure simulator error against hardware; a poster cited by the survey lists a single-core error of 11.1% for Sniper on a Nehalem part for part of SPLASH-2 **[verify]**. The point for us: simulated cycles are not wall-clock, and relative accuracy and absolute accuracy differ. This matches what we see for `pytest` and `pip install`, where valgrind's count is far above native time.

**ChampSim** (Gober et al., arXiv 2210.14324 **[verify]**) is the trace-driven simulator we use to run the bimodal, gshare, perceptron and hashed-perceptron predictors.

## 7. Branch prediction

**Perceptron predictor** (Jimenez and Lin, HPCA 2001). Uses a perceptron instead of two-bit counters; at a 4 KB budget it cut SPEC 2000 misprediction rates by 10.1% over gshare.

**TAGE and TAGE-SC-L** (Seznec, CBP-2014 and CBP-2016). Tagged tables with geometric history lengths, plus a statistical corrector and a loop predictor. The 64 KB submission reached 3.986 MPKI on the CBP-5 training traces. The CBP-2025 description calls TAGE-SC-L the most accurate published predictor at a fixed budget.

**Hard-to-predict branches** (Bullseye, arXiv 2506.06773): over half of TAGE-SC-L's remaining mispredictions come from a small set of branches. This supports counting mispredictions per command, since a few data-dependent branches can dominate the cost.

**Top-down analysis** (Yasin, ISPASS 2014). Splits slots into front-end bound, back-end bound, bad speculation and retiring. We use it (via `toplev`) to explain which category dominates a command.

Relevance: method 5 counts mispredictions with these predictors and charges 15 cycles per mispredict. Prior branch-prediction work evaluates on SPEC or CBP traces. We apply it to agent commands.

## 8. Benchmarks and agent environments

**SWE-bench** (Jimenez et al., ICLR 2024, arXiv 2310.06770): 2,294 GitHub issues from 12 Python repositories. **SWE-bench Verified**: 500 human-filtered instances with an OpenAI collaboration. **mini-swe-agent**: a roughly 100-line agent whose only tool is bash. Each instance runs in its own Docker image. The 20250807 GPT-5 trajectories on the public SWE-bench bash-only leaderboard are our command source. No earlier paper publishes per-command durations for this workload, so we measure them.

## 9. Gap

| Question | Prior work | What is missing |
|---|---|---|
| Does the serving system know a call's duration before it runs? | Continuum (per-first-word mean), TokenCake (declared estimate), InferCept (needs an estimate) | An estimate that reads the work in the command, not its label |
| Can duration be read mid-call? | Ask the Tool, Don't Guess | A pre-call estimate; the pin decision happens before progress exists |
| Can time be predicted from code? | WCET, uiCA/Ithemal (basic blocks), RLM/CodeComplex (single programs) | Whole shell commands in a repository environment |
| How good is simulated time against wall-clock for real commands? | Simulator validation on SPEC/PARSEC | Agent commands, including process start-up and test runners |
| Is there per-command ground truth for SWE-bench Verified? | None found | 6,425 commands with wall-clock, plus six estimates per command |

Positioning: the work estimates `work_amount x environment_rate`. The work term is a property of the command. The rate term is a property of the machine. Prior serving systems fold both into one historical average; the instruction-level literature estimates the work term but not for agent commands.

## 10. Where each section is used in the paper

| Review section | Paper section |
|---|---|
| 1, 2 | Introduction, Background |
| 3, 4 | Related work (prediction for scheduling); motivates reporting rank correlation |
| 5 | Predictors 3 and 6; related work |
| 6 | Predictor 4; methodology; threats to validity |
| 7 | Predictor 5 |
| 8 | Methodology |
| 9 | Introduction (contributions), Discussion |

## Open items

- Full-text read for the **[verify]** entries before citing specific numbers.
- Check authors for the 2026 arXiv entries (author lists in `refs.bib` are marked where incomplete).
- Search for any paper published after Dec 1, 2026 that cites Continuum and reports tool durations; none was found so far.
