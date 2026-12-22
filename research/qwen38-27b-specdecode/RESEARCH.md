# Qwen3.8-27B (dense) speculative decoding + MXFP4 optimization: consolidated research

Date: 2026-09-28. Machines: M4 base, **M4 Max 128GB** (40-core GPU, 546 GB/s), **M3 Ultra 512GB** (80-core GPU, 819 GB/s).
Scope: everything needed to start optimization work in the `~/mlx` / `~/mlx-lm` forks. All numbers cite sources; provenance labels: [M] measured by a third party, [V] vendor-published, [E] estimate/extrapolation (never a measurement).

---

## 1. Target facts (verified against live HF repos, 2026-09-28)

`Qwen/Qwen3.8-27B`: 27.78B dense, `Qwen3_5ForConditionalGeneration`, 64 layers = 48 Gated DeltaNet linear-attention + 16 full attention (interval 4), hidden 5120, heads 24/4 GQA head_dim 256, vocab 248320, 262144 native ctx, multimodal, Apache 2.0, **ships a native MTP head** (`mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false`).

**Family identity (the mining premise, verified):** Qwen3.5-27B / Qwen3.6-27B / Qwen3.8-27B are structurally identical: same config fields, **same 1199 tensors totaling 55.56 GB including the same 15 `mtp.*` tensors** (compared via `model.safetensors.index.json`). Tokenizers: 3.5 and 3.6 `tokenizer.json` sha256-identical; 3.8 adds exactly 7 audio/TTS special tokens (ids 248070-248076) never emitted in text runs; base BPE identical.

**Local-code gotchas:**
- `mlx_lm/models/qwen3_5.py:350`: `sanitize` **strips `mtp.*` weights on load** — stock mlx-lm drops the MTP head. To use it: load the split sidecar (`mlx-community/Qwen3.8-27B-MTP-*`) as a draft model via `mlx_vlm --draft-model`, or patch sanitize (AirRunner/mlx-lm `feat/mtp-native`, PR 990, is the reference).
- Small same-vocab siblings exist (Qwen3.5-0.8B/2B/4B/9B, all vocab 248320, all carry `mtp_num_hidden_layers: 1`) but classic small-LM drafting is unmeasured and dominated by trained heads.

## 2. Drafter landscape (what exists, exact repos)

| Drafter | Qwen3.5-27B | Qwen3.6-27B | Qwen3.8-27B |
|---|---|---|---|
| DFlash v1 (block 16) | `z-lab/Qwen3.5-27B-DFlash` (6L, taps [1,10,18,27,35,44,52,61]) | `z-lab/Qwen3.6-27B-DFlash` (5L, taps [1,16,31,46,61], 3.46 GB) | none official |
| DFlash 2 (block 8) | none | none | `z-lab/Qwen3.8-27B-DFlash2` = `incoai/...` (~2B, taps [5,19,33,47,61]) + GGUF |
| DSpark | none | `satgeze/Qwen3.6-27B-DSpark` (4B, block 15) | `RadixArk/Qwen3.8-27B-DSpark` (self-contained embeds) + `RedHatAI/Qwen3.8-27B-speculator.dspark` (reuses target embeds) |
| MTP split | `trevon/Qwen3.5-27B-MLX-MTP{,-4bit}`, unsloth GGUF | `mlx-community/Qwen3.6-27B-MTP-{4bit,5bit,bf16}` | `mlx-community/Qwen3.8-27B-MTP-{4bit,8bit,bf16,mxfp4,mxfp8,nvfp4}` |
| EAGLE-3 | `VirVen/Qwen3.5-27B-EAGLE3-v2` (never benchmarked) | `VirVen/Qwen3.6-27B-EAGLE3`, `Ex0bit/...-PRISM-EAGLE3` | none |

Apple-Silicon runtimes: MLX-family (`bstnxbt/dflash-mlx`, `ARahim3/mlx-dspark`, `Aryagm/dflash-mlx`, oMLX, mlx-serve, MTPLX, `mlx_vlm --draft-kind dflash`), llama.cpp (`--spec-type draft-mtp|draft-dflash|draft-eagle3|ngram-mod`, merged PRs #22673/#27342). llama.cpp GGUF-MTP on Metal is fragile (doubled-memory mmap bug, `-ngld` defaults 0, measured regressions at 4-bit); prefer MLX paths.

## 3. Measured performance (Apple Silicon, family-wide)

**M4 Max 128GB:**
- Qwen3.8-27B 4-bit + native MTP, mlx-serve: **68-73 t/s** single stream (versioned median-of-3, declared this-exact-chip) [M]. Multi-stream spec verify: 119-122 t/s aggregate [M]. Baselines: ~29 t/s LM Studio 4-bit, ~16.6 t/s Ollama Q4_K_M.
- 8-bit + z-lab DFlash (mlx_vlm, abliterated 3.6 variant): **16.4 -> 55.3 t/s (3.38x)**; bf16 9.0 -> 33.2 (3.67x) [M], junafinity blog.
- MXFP4 4.25bpw Qwen3.6-27B vanilla decode: **27.7 t/s** [M], lemuralabs card.
- 36GB M4 Max, oMLX + DFlash2: 35-50 t/s, up to 3x wall [M].

**M3 Ultra 512GB:**
- Same-harness controlled A/B (Ollama PR #17865): plain 4-bit AR **34.8 t/s**; DFlash2 speedup **1.82x => ~63 t/s** [M], MTP 1.75x. (Versus 2.59x DFlash2 on M5 Pro in the same harness: spec uplift shrinks on non-M5 chips because M5 Neural Accelerators cheapen verify.)
- bf16 + DFlash v1 (mlx_lm): 12.6 -> **42.3 t/s (3.37x)**, 7.33 accepted/step [M], sw30labs.
- 234k-token context, oQ4e + DFlash2, oMLX: 3.91 -> **18.61 t/s (4.76x)**, prefill -36%, break-even ~4,100 generated tokens [M], omarshabab.
- Transfer calibration: M3 Ultra achieves ~68% of theoretical bandwidth on this workload vs ~88% on M4/M5 laptops; naive bandwidth-ratio scaling from M5 Max over-predicts Ultra by ~30% [M, same PR].

**M5 family (proxy data):** dflash-mlx on M5 Max 64GB: Qwen3.6-27B-4bit 2.78-3.06x sustained to 16k ctx (60.8-98.1 t/s) while Qwen3.5-27B-4bit decays 2.37x@1k -> 1.34x@8k (**drafter-specific long-context behavior, not architectural**) [M]. MTP depth sweep M5 Pro (Ollama): AR 16.86 -> MTP d7 37.59 -> DFlash2 d5 43.69 t/s [M]. MTPLX M5 Max: 87.6 t/s rewrite / 58.7 coding [V].

**Acceptance references:** DFlash2 on Qwen3.8-27B mean acceptance 4.80 vs MTP 4.28 vs DSpark 3.62 (H200, third-party aggregate); per-workload 4.10-5.46 [V+M].

## 4. Cross-family drafter pairing

- **Mechanics: works.** Every self-contained drafter (DFlash v1/2, RadixArk DSpark, EAGLE) declares hidden 5120 / 64 target layers / vocab 248320 and loads against any of the three targets; lossless verification guarantees output correctness regardless of acceptance.
- **Evidence acceptance transfers:** z-lab/dflash [issue #149](https://github.com/z-lab/dflash/issues/149): Qwen3.6-35B-A3B-DFlash drafter on a different RL-post-trained checkpoint held **97-98% acceptance** ("drafts are target-relative, not target-specific"). No published 3.5/3.6/3.8 cross-pairing; mlx-dspark maintainer treats drafters as variant-specific; `--mode auto` refuses cross-pairing by name but `--drafter <path>` pairs anything (validates dims + hidden-state tap probe only).
- **Hazard:** `RedHatAI/...speculator.dspark` reuses target embeds/lm_head; its mask token (248070) reads an untrained padding row on 3.5/3.6 targets. Use RadixArk's self-contained head for cross-pairing.
- **Specific hypothesis to test:** z-lab Qwen3.6-27B-DFlash (measured 16k-ctx staying power) on the Qwen3.8-27B target; if acceptance ~90%, it beats anything published for 3.8 on MLX beyond 8k context.

## 5. Quantization evidence (formats are not equal)

**Quality (recovery % vs bf16, Llama-3.1-8B W4A4 unless noted, [arXiv:2509.23202](https://arxiv.org/abs/2509.23202)):** MXFP4-RTN **87.83** (worst common 4-bit; power-of-two scale bias), MXFP4+GPTQ **89.47**, MXFP4 MR-GPTQ (rotation HT32 + GPTQ) **93.31**, INT4-GPTQ 92.75, NVFP4-RTN 94.67. Qwen3.8-27B-specific: NVFP4 W4A4 uniform costs **+0.72 PPL @4K** ([arXiv:2609.04098](https://arxiv.org/html/2609.04098)). MLX-side: lemuralabs Qwen3.6-27B mxfp4 4.25bpw = KL 0.034 nats, 92.4% top-1 agreement, +0.87% PPL [V]. Conclusion: **the user thesis holds in the literature: MXFP4 needs calibration; with GPTQ-style packing it matches/beats affine int4 GPTQ; uncalibrated MXFP4 is the worst 4-bit option.** Stock `mlx-community` 4bit is affine RTN (no card numbers at all); upstream `mlx_lm.quant.gptq` is affine-only (no `mode` param), so the local `~/mlx-gptq` toolchain is the only GPTQ+MXFP4 path.

**Acceptance x quant (from dflash/DSpark issues + mlx-dspark benches):**
- Target 8-bit -> 4-bit (same drafter): accepted length -6% (DFlash2 5.42->5.09) to -13% (DSpark 5.55->4.83) [M]. FP8 -> NVFP4 target: -2.6pp token acceptance [M]. Uniform W4A4 NVFP4 target acceptance (0.897) *beat* FP8 (0.771) in vLLM recipes: recipe quality matters more than bpw.
- Drafter weight-only quant >= 4 bpw: ~neutral for acceptance (Q8 vs Q4 within noise; even 2.33bpw GGUF only -3..-8%) [M]. **w4a16 activation-quantized drafter collapses (6.25%)**; w4a32 restores 75% [dflash #160]. Never activation-quantize the drafter on Apple Silicon.
- The famous "quantized target kills acceptance" report (dflash #152) was refuted by its own precision ladder (acceptance flat across ~2bpw of target quant; the pair was broken for other reasons).

**Mixed precision for qwen3_5 hybrid:** keep bf16/fp16: embeddings, lm_head, conv1d, norms, `A_log`/`dt_bias`, **MTP head**, vision tower. GDN: 4-bit weights fine, **state must stay bf16/fp32** (do not quantize recurrent state; delta rule self-heals weight error). gpt-oss precedent: good MXFP4 results came from QAT; GPTQ calibration is the post-hoc substitute.

**Kernel reality on M3/M4 (no hardware MXFP4 path; that is M5-NAX only):**
- Decode matvec: affine `qmv_fast` (gs64) vs mxfp4 `fp_qmv_fast` (gs32, e8m0 decoded in-kernel by `qdot`, fp_quantized.h:81). **Open question, unmeasured for dense 27B batch-1:** mxfp4 moves ~5% fewer bytes (4.25 vs 4.5 bpw) but pays heavier dequant ALU; local `/Users/kearm/benchmarks/lfm25-mxfp4-2026-07-22/REPORT.md` showed mxfp4 batch-1 decode 1.86-2.6x over bf16 but prefill -14..-29% (compute-bound widths regress). Day-one A/B: affine4 vs GPTQ-mxfp4 vs RTN-mxfp4 on identical prompts.
- Verify width: `qmv_wide` caps at 5 vecs/tg; fp variant k_lanes=16 => 4 rows/tg; **M >= 13 (M4 Max) / 12 (M3 Ultra) crosses to 32x32-tile `qmm_t`** with severe padding waste. This is the mechanism behind the dflash "block <= 5 for quantized targets" rule.
- nvfp4 is excluded from `qmv_wide` when a global scale is present (quantized.cpp:1815); lm_head N=248046 misses `qmv_fast` N%8 alignment (vocab padding is free speed).
- MLX >= v0.32.3 required (fp_qmv N<8 scale fix #3804, quantized-dim %32 corruption fix, GDN Metal kernels).

## 6. Logit distillation onto drafters: prior art (the alignment question)

**People/projects (full table in session history; load-bearing subset):**
- **DistillSpec** — Yongchao Zhou, Kaifeng Lyu, Rishabh Agarwal et al. (Google DeepMind), ICLR 2024, [arXiv:2310.08461](https://arxiv.org/abs/2310.08461). The canonical logit-KD-for-drafters paper: acceptance bounded by on-policy TVD; divergence is a hyperparameter (FKL/RKL/JSD/TVD); on-policy drafter-generated data beats fixed datasets. 10-45% speedup over standard SD.
- **EAGLE-3** — Yuhui Li, Fangyun Wei et al. (SafeAILab). Paper trains token prediction with training-time test; the production implementations (SpecForge `core/loss.py`, speculators) train it as **forward KL against captured target distributions**, i.e. EAGLE-3 as shipped IS logit KD.
- **SpecForge** (SGLang/LMSYS) and **speculators** (vLLM/Red Hat) — the production training frameworks. speculators exposes `--loss-fn {kl_div, rkl, jsd, ce, tv, nla, lk_hybrid}` all full-vocab fused; SpecForge v0.3 ships a `qwen3.6-27b-dspark` example config. Both support offline (precomputed states/probs, ~12 TB scale) and online training, plus response-regeneration pipelines.
- **LK losses** — Samarin, Krutikov et al. (Nebius), ICML 2026, [arXiv:2602.23881](https://arxiv.org/abs/2602.23881). Acceptance-aware losses: L_LK = -log(sum min(p,q)), hybrid KL/TV with alpha-scheduled lambda; +3.9% (EAGLE-3) to +8.3% acceptance over KL at equal data. Their finding: KL-from-scratch on target-generated responses already beats the best public EAGLE-3 checkpoints.
- **DSpark** — Cheng et al. (PKU + DeepSeek-AI), [arXiv:2607.05147](https://arxiv.org/html/2607.05147v1): loss = **0.1*CE + 0.9*TV(draft||target) + 1.0*BCE(confidence)**, position-weighted exp decay, on-policy per-target regenerated data (1.3M samples). The strongest published logit-matching drafter recipe; RadixArk's Qwen3.8-27B head is SpecForge-trained with it.
- **DFlash/DFlash2** — Chen, Liang, Liu (UCSD; released via z-lab, DFlash2 via Inco AI): hard-label **CE only** (no distribution matching) with position decay; DFlash2 adds architecture (path selector + dynamic conv), not new KD.
- Adjacent: **FastMTP** (Tencent, weighted CE on self-distilled data, MTP acceptance 1.83->2.66), **AdaSPEC** (NeurIPS 2025, selective KL), **Draft-OPD** (on-policy KD at draft-induced states, beats DFlash by 13%), Qualcomm direct-alignment (arXiv:2403.00858).

**The gap we can own:** nobody has published **sibling re-alignment** — warm-start a drafter trained on checkpoint A, KD-align to sibling checkpoint B (top-K KL / LK, few epochs), with acceptance-vs-retrain and cost-vs-retrain curves. Every per-target result retrains from scratch; Inco sells bespoke per-finetune drafter training, which is commercial proof the gap is real. Qwen3.5/3.6/3.8-27B with verified identical structure is the ideal testbed.

**Recipe (if we run it):** regenerate 100-600K responses with Qwen3.8-27B greedy in the served reasoning mode (speculators response-regeneration; ~17-100 H100-hours at 70B scale, less at 27B), train with speculators/SpecForge starting from `kl_div`, ablate `lk_hybrid`, warm-start from `z-lab/Qwen3.6-27B-DFlash` or `RadixArk/Qwen3.8-27B-DSpark`, 1-3 epochs (~8-16 H100-hours from scratch; warm-start should land well under). Success bar: beat the 4.80 acceptance of stock DFlash2 or match it at <20% of retrain cost.

## 7. Optimization roadmap (kernel-level, in `~/mlx` fork)

Ranked by (evidence it is a bottleneck) x (payoff for our workload):
1. **`fp_qmv_wide` tile/k_lanes tuning for M=2..12** (fp_quantized.h): fp carries 4 rows/tg vs affine 8; raising the effective verify ceiling from ~5 toward 12 directly multiplies accepted-token throughput. Bench with `benchmarks/python/qqmm_bench.py`.
2. **M-specialized `qmm_t` below the 32x32 tile** (quantized.h:1087+): 16-row tiles or raising the vecs-per-tg cap removes padding waste at M=13-31 and dissolves the block<=5 constraint entirely.
3. **SDPA multi-row vector kernel** for S*GQA in (32,64], D=256 (scaled_dot_product_attention.cpp:794 gate): llama.cpp's analogous per-device multi-row vec kernels bought 1.75x kernel-level on M4 Max-class (merged #25750/#26570); port the idea.
4. **GDN chunked path**: mlx-lm's `gated_delta.py` JIT kernel is sequential over T; core ships an unused fused chunk-8 `mx.fast.gated_delta_update` (gated_delta_update.cpp, Dk=Dv=128 qualifies). Wire qwen3_5 to it for prefill (and study verify).
5. **mxfp4 decode fast path**: simdgroup-dot or LUT `qdot`; also make nvfp4-global-scale eligible for `qmv_wide` (our GPTQ artifacts can carry folded tensor scales).
6. **lm_head vocab padding to N%8==0** for `qmv_fast` eligibility (free, do first).

Integration points: spec-decode loop `mlx_lm/generate.py:476` (`speculative_generate_step`, verify = one forward at S=num_draft+1, rollback via `trim_prompt_cache`); model `mlx_lm/models/qwen3_5.py` (layer loop :293 for hidden-state taps; sanitize :350 strips MTP); drafter adapters reference: `Aryagm/dflash-mlx dflash_mlx/adapters.py`.

## 8. Experiment plan (ordered)

- **E0** Finish mlx-gptq Stage B (pack + PPL) for Qwen3.8-27B GPTQ-MXFP4: first published quality eval for any 4-bit of this family. Repo `~/mlx-gptq` has uncommitted capture/sequential changes; commit them first.
- **E1** Day-one A/B on M4 Max: targets {affine4 RTN, GPTQ-MXFP4, RTN-MXFP4, 8-bit} x drafters {DFlash2 w8, DFlash2 w4, DSpark(RadixArk) bf16, MTP-8bit, MTP-4bit} x block {3,5,8} x ctx {1k,8k,16k}. Metrics: acceptance/tokens-per-cycle + t/s via dflash-mlx benchmark JSON; include an 8-bit-target control arm to isolate the 4-bit acceptance penalty. Answers: affine-vs-mxfp4 batch-1, MTP head 4-vs-8 bit, block-size-on-M4Max.
- **E2** Cross-pairing arms: z-lab 3.6-DFlash -> 3.8 target; 3.8-DFlash2 -> 3.6 target. Hypothesis from #149: acceptance >= 90% of matched.
- **E3** Kernel work per section 7, measured with the in-repo bench harnesses; e2e check via E1 harness.
- **E4** (optional, rented GPUs, on-demand never spot) sibling re-alignment KD per section 6.
- Machine assignment: M4 Max = dev loop; M3 Ultra = long-context arms + final numbers; M4 base untouched (no data, low ceiling).

## 9. Repo / artifact map

- `~/mlx` RESMP-DEV fork of ml-explore/mlx @ v0.32.3-1-g53aa45667 (kernels live here). **`~/MLX` is a case-duplicate clone of the same repo/remotes/commit, likely stray; confirm and remove one.**
- `~/mlx-lm` RESMP-DEV fork of ml-explore/mlx-lm @ post-v0.31.3 (models, spec-decode loop, quant CLI; GPTQ affine-only upstream).
- `~/mlx-gptq` = RESMP-DEV/mlx-gptq-mxfp (GitHub + HF remotes); has uncommitted Stage-A/B changes; produced `~/models/Qwen3.8-27B-MLX-GPTQ-MXFP4` artifacts and prior LFM2.5/Gemma-4 GPTQ-MXFP4 builds.
- `~/benchmarks/lfm25-mxfp4-2026-07-22/REPORT.md`: prior M4 Max mxfp4-vs-bf16 experiment (decode wins, prefill regresses).
- `~/mlx-lm/research/qwen38-flash/`: **different project** (Qwen3.8-Flash-Next MoE, parallel session, worker script possibly still running). Do not touch.

## 10. Corrections issued during research + standing open questions

Corrections vs common belief: DistillSpec first author is Yongchao Zhou (not Zifei Shan); DFlash authors are UCSD (Chen/Liang/Liu) released via the z-lab org, DFlash2 via Inco AI; EAGLE-3 "not KD" is false in production implementations (KL against target probs); "quantized target kills DFlash acceptance" was refuted (dflash #152 ladder); several M4 Max numbers floating online are actually M5 Max / M4 Pro.

Open questions (measure, do not assume): affine4-vs-mxfp4 batch-1 dense decode on M3/M4 (bandwidth vs dequant-ALU, no same-model A/B exists); MTP head 4-bit vs 8-bit acceptance (mlx-community cards carry zero numbers); hidden-state drift vs acceptance unquantified anywhere; acceptance at temp ~0.6/top-p 0.95 (our serving regime) unreported on Apple Silicon; cross-family pairing acceptance (E2); whether the GDN sequential verify kernel is latency-bound at S=6 (flame it during E1).
