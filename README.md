# Pharma Agentic Marketing-Mix Copilot

An end-to-end, agentic **Bayesian Marketing Mix Model (MMM)** copilot for
pharma commercial analytics: it ingests brand media spend and prescription
volume, fits a Bayesian MMM (informed priors, closed-form MAP, and a
**custom** parallel-chain MCMC sampler), diagnoses what's driving recent
performance, and produces a **scoped, guideline-grounded** natural-language
recommendation for budget reallocation -- with a governance layer that
logs the full data-to-recommendation lineage and flags when a human needs
to review before anything is acted on.

**100% synthetic data.** No real brand, drug, patient, or company data is
used anywhere in this repository. "Zentryx" is a fictional example brand
invented purely to give the RAG layer something realistic to retrieve
from.

## Why this project

Built specifically in response to a Bristol Myers Squibb *Sr. Manager,
Commercial AI and Advanced Analytics* job description, which asked for
hands-on experience with: Bayesian Marketing Mix Modeling (informed
priors, MAP estimates, parallel MCMC chains), RAG pipelines over brand
knowledge bases, multi-agent orchestration progressing from descriptive
through causal and root-cause analysis to predictive recommendations, and
responsible-AI governance (explainability, auditability, human-in-the-loop).
Rather than describe familiarity with these concepts, this repo
implements all of them, on synthetic data, with a full test suite proving
each piece actually works -- including recovering known ground-truth
parameters from data, which is the strongest evidence a Bayesian model
implementation is actually correct.

## Architecture

```
load_data -> descriptive_agent -> causal_agent -> root_cause_agent
          -> recommendation_agent -> governance -> END
```

Orchestrated as a real **LangGraph** `StateGraph` (`src/agents_orchestrator.py`),
each node independently testable:

1. **`load_data`** -- simulates 104 weeks of weekly spend (TV, Digital,
   HCP Detailing, Sampling, Congress) and resulting TRx (total
   prescriptions), generated from known ground-truth parameters
   (`data/simulate_pharma_data.py`).
2. **`descriptive_agent`** -- pure descriptive analytics: recent-vs-prior
   trend in TRx and spend per channel. No modeling yet.
3. **`causal_agent`** -- the Bayesian MMM (`src/bayesian_mmm.py`):
   - Media transforms (`src/transforms.py`): geometric adstock (carryover)
     + Hill saturation (diminishing returns), parameterized by
     domain-informed hyperparameters per channel.
   - **MAP estimate**: closed-form posterior mean for the Gaussian-prior /
     Gaussian-likelihood linear coefficients (intercept, trend, seasonality,
     one beta per channel).
   - **Custom Metropolis-Hastings MCMC sampler**, run as **4 parallel
     chains** from dispersed starting points, with the proposal covariance
     tuned to the Roberts-Rosenthal optimal-scaling constant
     (`2.38^2/d * posterior_covariance`) -- this is what took acceptance
     rates from ~1% (untuned, effectively stuck) to a healthy ~30%.
   - **Gelman-Rubin R-hat** convergence diagnostic across chains.
   - Channel contribution extraction and ROI (attributed TRx per media
     dollar).
4. **`root_cause_agent`** -- attributes the recent TRx trend to whichever
   channel's *modeled contribution* moved the most, using only the causal
   agent's own numbers (no re-deriving the answer a different way).
5. **`recommendation_agent`** -- computes per-channel spend elasticities
   (`src/validation.py`'s sensitivity analysis), retrieves the relevant
   brand-guideline passage via a **TF-IDF RAG layer**
   (`src/rag_knowledge.py`) over synthetic brand-guideline / KPI-definition
   documents, and produces a natural-language recommendation. The LLM (or
   deterministic fallback, if no API key is set) is **explicitly scoped**:
   it may only reference channels, numbers, and guideline text computed or
   retrieved upstream -- it cannot invent a channel or figure that wasn't
   actually in the pipeline's own output. Enforced and tested
   (`tests/test_agents_orchestrator.py::test_recommendation_only_references_real_channels`).
6. **`governance`** -- assembles a full audit trail (`src/governance.py`):
   data lineage -> model lineage (MAP estimate, R-hat, MCMC acceptance
   rates) -> insight lineage (descriptive summary, root cause, ROI) ->
   recommendation lineage (text, mode, grounding sources) -- and flags
   `human_review_required = True` whenever MCMC convergence is poor
   (R-hat > 1.10) or the proposed reallocation exceeds the brand
   guideline's approval threshold (>15%, pulled directly from the RAG
   knowledge base rather than hardcoded twice).

## Design decisions worth discussing in an interview

- **Adstock/saturation params are fixed, informed priors; only the linear
  coefficients are Bayesian-inferred.** This is a deliberate scoping
  choice to keep the custom sampler small, fast, and fully diagnosable
  (closed-form MAP as a sanity check for the MCMC), rather than jointly
  sampling a much higher-dimensional, non-conjugate posterior. Documented
  explicitly rather than left implicit.
- **Custom MCMC instead of a probabilistic-programming library (PyMC/
  Stan/NumPyro).** Chosen so the repo has zero heavy dependencies and so
  every step of the inference -- log-posterior, proposal tuning,
  convergence diagnostics -- is visible and explainable line-by-line,
  matching this project's general explainability-first philosophy.
- **TF-IDF RAG, not dense embeddings.** Same reasoning as the sampler
  choice: retrieval is auditable (you can see exactly which guideline
  passage grounded a recommendation).
- **Scoped LLM usage, both in the RAG layer and the recommendation
  agent.** The model is only ever allowed to synthesize/narrate
  already-retrieved or already-computed facts, never to introduce new
  ones. This is the same discipline used in this author's other
  LLM-in-the-loop projects.
- **Honest fallback, not a hard API dependency.** With no
  `ANTHROPIC_API_KEY` set, both the RAG layer and the recommendation
  agent fall back to deterministic, template-based text instead of
  failing -- so the full pipeline (and full test suite) runs end-to-end
  with zero configuration.
- **Governance logic lives in one module, not scattered across agents.**
  `human_review_flags()` is the single source of truth for when a human
  needs to step in, called from the orchestrator rather than
  reimplemented inline.

## Verified results

Parameter recovery (MAP vs. the actual simulation ground truth, 104 weeks,
seed 7) -- the strongest check that the Bayesian model is implemented
correctly, since we know the true answer:

| Channel | True beta | Recovered (MAP) |
|---|---|---|
| TV | 55.0 | 55.4 |
| Digital | 40.0 | 41.4 |
| HCP Detailing | 70.0 | 77.0 |
| Sampling | 35.0 | 35.7 |
| Congress | 18.0 | 19.9 |

MCMC diagnostics (4 parallel chains, 6,000 iterations, 2,000 burn-in):
acceptance rates ~28-35% (within the theoretically ideal range for
random-walk Metropolis), all parameters' Gelman-Rubin R-hat < 1.01
(converged).

12-week holdout backtest: MAPE 0.33%, R-squared 0.997; 90% credible
interval empirical coverage on the holdout was 100% (12 points is a small
sample, so this is directionally well-calibrated rather than a tight
statistical claim -- documented honestly rather than oversold).

Full test suite: **36 passing tests** across data simulation, media
transforms, the Bayesian MMM (including parameter recovery and MCMC
convergence), validation/backtesting, the RAG layer, the governance
module, and full end-to-end orchestrator runs.

## Repository layout

```
data/
  simulate_pharma_data.py     synthetic spend + TRx generator (known ground truth)
  knowledge_base/              synthetic brand-guideline / KPI markdown docs (RAG source)
src/
  transforms.py                adstock + saturation
  bayesian_mmm.py               MAP, custom MCMC, R-hat, contributions/ROI
  validation.py                 backtest, calibration, sensitivity analysis
  rag_knowledge.py               TF-IDF retrieval + LLM-with-fallback
  agents_orchestrator.py         LangGraph multi-agent pipeline
  governance.py                  audit trail + human-in-the-loop logic
tests/                           36 pytest tests across every module
```

## Running it

```bash
pip install -r requirements.txt
python -m src.agents_orchestrator      # runs the full agentic pipeline end-to-end
pytest tests/ -v                       # 36 tests
```

No API key is required -- the pipeline runs on the deterministic fallback
path by default. Set `ANTHROPIC_API_KEY` to route the RAG answers and the
final recommendation through an actual LLM call instead.
