# Toyoshima processed-signal visual review

_Pre-analysis scope for an independent visual-only review; no traces have been judged in this note._

---

## Scope and blinding

The review covers only the 20 frozen records in `experiments/toyoshima_state_sufficiency/source_plan.json`, using the upcoming record-gallery PNGs. I have read the source-plan metadata/cohort and `experiments/toyoshima_observable_state/data_contract/contract.json`; I have not opened old results, model outputs, losses, or performance summaries. Visual judgments will be recorded before any loss comparison and will not be revised in light of performance.

The contract identifies each signal as an existing processed float32 YC2.60 YFP/CFP ratio, shape `(channel_count, 6000)`, with literal row labels. The y-axis represents the stored scaled ratio, not raw fluorescence, voltage, or dF/F; the x-axis is stored sample index, not a validated physical-time axis. The contract records upstream median/outlier handling and filling, linear detrending, and per-trace mean subtraction/standard-deviation scaling, while exact temporal support and edge handling remain unknown. A missing label remains missing; identify present traces only by the current `calcium_ids/{sample_id}.txt` literal row mapping, never by old E5 channel identities or inferred row position. The gallery must show the actual full stored trace, without additional smoothing, filling, normalization, clipping, or decimation. I will review only delivered static PNGs and will not inspect new acquisitions, raw YFP/CFP movies, or use network access.

## Visual description, not a quality gate

For each record and each available named trace, describe visible continuity and broad signal shape, noting conspicuous gaps, flat/platform-like segments, abrupt joins, or visually extreme display values when present. A sudden peak, slow drift, or multiple apparent states is not by itself evidence of processing failure because stimulus context and underlying activity are not established here. Do not impose a common good/bad threshold, require every animal or stratum to improve, or turn a flag into a post-hoc exclusion. Retain every animal and the frozen scoring domain in the eventual aggregate report.

These notes describe only the visual plausibility and legibility of the supplied processed traces. They cannot establish authenticity of raw fluorescence or ratio formation, tracking quality, physiological mechanism, or human approval. An all-finite trace, if observed, does not establish absence of upstream filling or filtering; the preprocessing contract already documents such steps, but not their exact temporal support or edge handling. Static-image resolution limits will be stated; no claim will exceed what is visible in the delivered full-span plots.

## Review record

Once the actual gallery is available, inspect each PNG directly and create the final `visual_review.json` and Chinese review note once, based on those observations. Record the record/animal identifiers, which named traces are present or label-missing, concise trace-specific visual observations, and any limited flag with its visual basis. Do not pre-create a pass/fail table or provisional observations. Keep this review separate from the subsequent frozen-weight loss comparison.
