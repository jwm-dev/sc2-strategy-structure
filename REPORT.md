# The smallest predictive strategic state in StarCraft II

**A trajectory study of professional play — 11 August 2026**

## Executive verdict

For the deliberately bounded question studied here—predicting the next 120 seconds of production,
expansion, technology, upgrade, and army commitments from omniscient macro history—the smallest
well-supported representation is **continuous and target-relative**.

An eight-coordinate supervised predictive state retains at least 95% of the held-out predictive
improvement of the entire 220–230-variable causal history in all three races. Four coordinates
retain 72%–82%. By contrast, hard states, soft mixtures, and causal Gaussian HMMs lose substantially
more information at equal or greater output dimension. Their performance keeps improving through
24 states rather than revealing a natural small vocabulary. HMM states are persistent, but that
persistence is not evidence that they are sufficient strategic states: static mixtures usually
predict better, geometric change points do not reliably align with direct commitments, and hybrid
models approach the continuous frontier mainly as their continuous residual grows.

There is one qualified exception. For Zerg, a 15-channel switching-plus-continuous code improves
mean held-out R² from .342 to .349 and repeats the small gain in both cross-era directions. This is
evidence worth testing, but it does not yet establish a hybrid strategic ontology: the hybrid has
nearly twice the code size of the eight-dimensional continuous model and has not beaten a matched
nonlinear continuous baseline.

The evidence therefore supports **a low-dimensional continuous predictive state for a specified
commitment horizon, embedded in a much higher-dimensional general game state**, with possible
race-specific nonlinear or switching corrections. It does not support a finite global catalogue
of strategies, a one-time build-order label, change points as commitment boundaries, or a claim
that all strategic information lives on a tiny unsupervised manifold.

**Recommendation:** make the thesis about learning and validating a *minimal predictive state* for
strategic commitments, including whether Zerg's residual switching signal survives stronger
continuous baselines and new targets. For the bot, implement the eight-dimensional predictive state
as an online strategic interface and use it to forecast concrete commitments before choosing
responses. Do not yet commit the project to fog-of-war inference or a particular neural
architecture.

## The structural question

The test is not “can we cluster games?” It is:

> What is the smallest causal representation of history that preserves the information needed to
> predict strategically meaningful future commitments in held-out games?

That wording makes three distinctions essential.

First, a useful state is defined by future predictive equivalence, not by visual separation or
reconstruction variance. Second, persistence alone is insufficient: a clock or slowly changing
economy can make a latent label stable without making it strategically sufficient. Third,
“smallest” requires an information–complexity frontier. A model with 24 mixture probabilities
should not be credited for approaching an eight-coordinate continuous code.

The study therefore compares four structural hypotheses rather than selecting one in advance:

| Hypothesis | Operational test | Result |
|---|---|---|
| Finite/compositional vocabulary | Hard and soft GMM/HMM states, K=2,4,8,16,24 | Not supported as a sufficient small state |
| Mostly continuous state | PCA and supervised predictive coordinates over dimension | Strongly supported for these targets |
| Hybrid switching + continuous | Causal HMM posterior plus within-mode residual coordinates | Weak Zerg-specific signal; otherwise not justified |
| None cleanly | Failure of every compact representation | Rejected for the defined 120-second targets; eight coordinates are near-sufficient |

## Data and causal prediction task

### Corpus

The compact corpus contains 4,006 valid game rows, 8,012 player rows, 179,908 30-second snapshots,
and 2,680,374 milestone events. It combines nine tournament packs from 2019 and 2023–24 in
[SC2EGSet](https://doi.org/10.1038/s41597-023-02510-7) with the 360-replay supplement to the
[AlphaStar Nature paper](https://www.nature.com/articles/s41586-019-1724-z). The structural tests in
this extension use the professional human games; the AlphaStar games remain a supplementary bot
signature analysis from the initial study. Exact source URLs and SHA-256 hashes are recorded in
[`data/SOURCES.json`](data/SOURCES.json).

The primary evaluation window is 180–600 game seconds. A sample is retained only if its entire
future target window is inside the game. All within-era splits are grouped by game. Models are fit
separately by player race, while opponent race and exact game time form a strong nonstrategic
context baseline.

### Direct future commitments

The target is the log count over the next 120 seconds in ten channels:

- expansions and gas structures;
- ground and air production structures;
- technology and defensive structures;
- upgrades;
- core, advanced, and air army production.

This replaces the earlier proxy based on changes in current resource-value stocks. Building targets
use construction starts. Upgrade starts are not exposed consistently by the tracker protocol, so
upgrades use completion events. Protoss army production uses unit starts; Terran and Zerg use unit
births, and races are never pooled in one model. This timing asymmetry is a limitation, but the
targets are direct actions rather than changes in inventory. Event counts, prevalences, and exact
definitions are in
[`commitment_target_summary.csv`](outputs/tables/commitment_target_summary.csv) and
[`temporal.py`](src/sc2_strategy/temporal.py).

### Candidate history and fair decoder

At each cutoff, the candidate history contains the current strategic snapshot plus snapshots at
30, 60, 90, and 120 seconds in the past and counts of the same commitment events in the previous
120 seconds. Depending on race this is 220–230 input variables. Only past and current values are
used.

Every representation feeds the same decoder: opponent race and time context plus the code, then a
standardized ridge regression. The main score is equal-target multivariate R² on log-count targets;
macro average precision is also retained in the tables. The unsupervised comparisons use
training-fold-only, per-time standardization to prevent simple game progression from defining the
geometry. Global standardization and robust per-time scaling are sensitivity checks.

Model output complexity is counted as scalar code channels: *d* for a continuous code, K−1 for a
hard or posterior mixture code, and K−1+d for a hybrid. Parameter counts are not identical—these
are representation-complexity rather than compute-complexity comparisons—but all codes get the
same downstream predictor and data split.

The discrete models are diagonal Gaussian mixtures and diagonal Gaussian HMMs. HMM codes use the
causal filtering distribution p(sₜ | x₁:ₜ), never a forward–backward posterior that can see the
future. Hybrids concatenate that filtered posterior with PCA coordinates of the observation's
within-mode residual.

The target-aware continuous state is a supervised reduced-rank bottleneck. A ridge predictor is fit
on the training history, its history-only predicted target vector is factored, and the first *d*
factors become the code. The complete construction is learned inside each training fold. Its rank
is necessarily bounded by the number of nonconstant targets, so it estimates the dimension needed
for *this target family and horizon*, not the intrinsic dimension of all SC2 strategy.

## Results

### 1. General history is not tiny

![Unsupervised representation frontier](outputs/figures/temporal_representation_frontier.png)

Unsupervised PCA needs many coordinates to preserve the future information in the full history.
The number of coordinates needed to retain 90% of the full-history improvement over context is 96
for Terran, 96 for Protoss, and 64 for Zerg; 95% requires 128, 128, and 96. Full-history R² is
.383 Terran, .325 Protoss, and .342 Zerg.

At comparable compact sizes, continuous representations dominate the alternatives. With roughly
seven or eight channels, continuous PCA reaches .239/.208/.260 for Terran/Protoss/Zerg, whereas an
eight-state soft HMM reaches .194/.161/.227 and a four-state plus four-residual hybrid reaches
.210/.173/.235. At 23–24 channels, continuous PCA reaches .288/.248/.300; a 24-state soft HMM reaches
.222/.182/.250; and an eight-state plus 16-residual hybrid reaches .280/.237/.294. The hybrid closes
the gap as continuous residual capacity is added, not because a small discrete code solves the task.

This is an important negative and positive result. The raw history contains moderately
high-dimensional information, so a tiny *generic* strategic manifold is not supported. But a
representation optimized for a specified future may still be much smaller.

### 2. The commitment-relative predictive state is about eight-dimensional

![Predictive bottleneck frontier](outputs/figures/predictive_bottleneck_frontier.png)

The supervised frontier changes the answer sharply:

| Representation | Channels | Terran R² | Protoss R² | Zerg R² |
|---|---:|---:|---:|---:|
| Time + matchup context | 0 | .171 | .132 | .197 |
| Predictive continuous | 1 | .226 | .197 | .239 |
| Predictive continuous | 2 | .270 | .246 | .279 |
| Predictive continuous | 4 | .324 | .291 | .316 |
| Predictive continuous | 8 | .377 | .325 | .342 |
| Full causal history | 220–230 | .383 | .325 | .342 |

The eight-coordinate state retains 97.3% of the full-history predictive improvement for Terran,
99.8% for Protoss, and 95.3% for Zerg. Four coordinates retain 72.3%, 82.3%, and 78.7%. Terran's
tenth coordinate raises retention to essentially 100%; Protoss and Zerg have no material gap left
at eight.

The result is not driven by one aggregate target. Averaged across races, the eight-dimensional
state nearly matches the full history for expansion (.219 versus .220 R²), gas (.293 versus .296),
ground production (.339 versus .340), technology (.260 versus .262), upgrades (.607 versus .609),
and each army channel. The detailed held-out rows are in
[`temporal_target_performance.csv`](outputs/tables/temporal_target_performance.csv).

This is the clearest answer the current data permit: the minimal state is not eight human-named
strategies. It is approximately eight continuous predictive coordinates whose combinations encode
the future consequences of a much larger history.

### 3. Discretization discards information even when it is soft and temporal

An eight-state HMM has seven code channels. In the target-aware predictive space, its hard code
scores .255/.214/.255 and its soft filtering posterior .268/.229/.266 for Terran/Protoss/Zerg. A
static eight-component soft mixture does slightly better at .280/.239/.272. A four-state hybrid
with four continuous residuals uses seven channels and reaches .303/.256/.292. All trail the
four-channel continuous code at .324/.291/.316.

Increasing K does not reveal a stable small vocabulary. Soft predictive HMM scores rise throughout
K=2,4,8,16,24. Even at K=24 (23 channels), they reach only .325/.260/.313, below the eight-coordinate
continuous code. Static 24-component mixtures are also below it at .342/.279/.324. The absence of a
small-K plateau, use of roughly 19–21 effective states at K=24, and shrinking dwell time as K grows
look like progressively finer quantization of a continuum rather than discovery of a finite lexicon.

HMM states nevertheless have real temporal persistence. At K=8, the probability of remaining in
the same state over the next 30 seconds exceeds the time-conditioned marginal expectation by .628
Terran, .643 Protoss, and .527 Zerg; median dwell is 90–100 seconds. Persistence is therefore a
regularity in play, but it is not sufficient for the stronger claim that those modes are a compact
predictive state.

### 4. Change points are not reliable commitment boundaries

![Persistence and change-point diagnostics](outputs/figures/temporal_persistence_change_points.png)

PELT change points were fit to eight-dimensional unsupervised trajectories under penalties 2, 4,
8, and 16. Their alignment with nearby directional commitments—expansion, air production, or
technology—was compared with time-matched non-change points. With per-time standard scaling,
Terran shows only a .003–.024 alignment lift; Protoss is near zero or negative and Zerg negative.
Under robust per-time scaling, all three races are negative or effectively zero.

The result is sensitive to scaling and fails the cross-race criterion. There are persistent
trajectory segments, but generic geometric boundaries should not be interpreted as strategic
decisions without a target-aware definition.

### 5. The conclusion survives the main artifact checks

![Robustness across scaling, history span, matchups, and eras](outputs/figures/temporal_robustness.png)

**Time progression and scaling.** Per-time standardization is the primary analysis. Global,
per-time standard, and per-time robust transformations change absolute scores, but none makes the
discrete models beat the continuous frontier. The targets are direct event counts and are never
simplex-normalized, avoiding the corner geometry that affected the earlier allocation-motif
analysis.

**History length.** On a fixed holdout, current state alone reaches .315/.266/.331 for
Terran/Protoss/Zerg. Adding 60 seconds of history reaches .372/.311/.353; extending to 120 seconds
reaches .379/.308/.352. Thus explicit memory helps, but most of its benefit is inside 60 seconds.
This does not mean earlier history can never matter; it says the current target and state summary
show little incremental linear value beyond that horizon.

**Matchups.** Across all nine player-race/opponent-race combinations, the general ordering remains
full history above compact continuous above hard/soft HMM codes. Low-sample or difficult same-race
matchups have lower scores, but they do not reverse the structural conclusion.

**Eras.** Training on 2019 and testing on 2023–24, and reversing the direction, preserves the
compact continuous result. The eight-coordinate predictive code nearly matches the full history in
every race and direction. For example, 2019→recent R² is .283 versus .284 for Terran, .228 versus
.227 for Protoss, and .297 versus .297 for Zerg. The exact transfer table is
[`temporal_predictive_cross_era.csv`](outputs/tables/temporal_predictive_cross_era.csv).

**Held-out games.** All main frontier values are means of three game-grouped folds; no player's
future window appears in the training fold used to construct its representation.

### 6. The hybrid result is a lead, not yet the conclusion

The largest tested target-aware hybrid uses an eight-state posterior plus eight continuous
residuals, or 15 output channels. It scores .370 Terran and .314 Protoss, below the
eight-coordinate continuous state. For Zerg it reaches .349, about .007 above both the continuous
state and full-history ridge. The gain is positive in all three folds and also appears in both
cross-era directions (.301 versus .297 for 2019→recent and .282 versus .276 for recent→2019).

Three interpretations remain viable: Zerg contains genuine persistent branching conditional on a
continuous state; the HMM supplies a useful nonlinear basis expansion; or the gain comes from the
larger code and model class. A matched nonlinear continuous model, repeated random starts, and
additional strategic targets are needed to discriminate them. It would be premature to call the
whole game hybrid on this evidence.

## What the evidence rules out

1. **A small finite global strategy vocabulary.** Hard states are lossy, soft states remain lossy,
   and no small-K saturation appears.
2. **Clustering as a substitute for predictive sufficiency.** Persistent or visually separated
   regions do not preserve the same future information as continuous coordinates.
3. **A tiny universal continuous manifold.** Unsupervised history needs 64–128 dimensions to retain
   90%–95% of predictive lift. Eight dimensions are sufficient only relative to the chosen target
   vector and horizon.
4. **Build order as a game-long state.** The initial analysis found opening milestones useful early
   but much weaker by six minutes; the new lag-history result likewise favors an updating state.
5. **Generic geometric change points as decision labels.** Alignment with direct commitments is
   small, race-inconsistent, and scaling-sensitive.
6. **A proven universal hybrid ontology.** The Zerg result is too small and unmatched in model
   capacity to support that claim.
7. **Architecture-first framing.** A linear target-aware bottleneck already compresses nearly all
   measured predictive information. Added machinery must beat this frontier, not merely fit replay
   trajectories.

These are claims about macro-strategic commitments represented in tracker data. They do not cover
positioning, attacks, retreats, scouting intent, spell use, or micro. Failure to predict those from
the eight-coordinate code would not contradict this result; it would expand the target definition
and may expand the minimal state.

## Recommended research problem

### Thesis

> Learn the smallest causal predictive state that is jointly sufficient for strategically
> meaningful SC2 commitments, determine when continuous state is insufficient, and test whether
> acting through that state improves decisions in a competitive bot.

The thesis contribution should be empirical and structural rather than an architecture claim:

- formalize predictive sufficiency as retained held-out improvement versus code complexity;
- expand the target family to commitment timing/hazards, cancellations, production allocation,
  tactical transitions, and spatially meaningful actions;
- compare linear reduced-rank state against matched nonlinear continuous bottlenecks, vector
  quantization, state-space mixtures, and switching-continuous models;
- use nested game-grouped validation, opponent/tournament holdouts, later-patch transfer, multiple
  seeds, and uncertainty intervals;
- test whether one shared state with race-conditioned readouts or three race-specific states gives
  the better accuracy–complexity tradeoff;
- investigate the Zerg hybrid residual as a preregistered secondary hypothesis rather than assuming
  it generalizes.

Scientifically, this asks whether strategic state is best defined by predictive equivalence in an
adaptive multi-agent process. It separates three notions often conflated in game AI: compression of
observations, human-interpretable modes, and sufficiency for future policy. SC2 is valuable because
the relevant state must summarize delayed, concurrent, and partly irreversible commitments, while
opponents and balance eras shift the data distribution.

### Competitive bot

The first bot component should expose the predictive state and direct commitment forecasts through
a stable online API. At each decision tick it should update the code from the bot's available game
history and output calibrated hazards or expected counts for expansion, production, tech, upgrades,
and army categories. A response layer can then compare a small set of reversible macro choices—add
workers, production, detection, defense, or counter-tech—against those forecasts.

The offline experiment should precede any strong fog-of-war claim. The present inputs are
omniscient, so the next implementation milestone is not automatically “build a defogger.” First
establish that the expanded full-information target set still has a compact state and that the
state adds decision value in replay counterfactuals or a controlled bot response task. Only then
measure how well legal observations can estimate it and whether active scouting is necessary.

## Implementation order and decision gates

1. **Package the predictive-state transformer.** Export fold-safe training and online transform
   code, target definitions, model cards, and per-race eight-dimensional baselines.
2. **Add targets that can falsify the eight-dimensional answer.** Include event hazards at multiple
   horizons (30/60/120/240 seconds), cancellations, spending shares without simplex-only scoring,
   attack/retreat commitments, and coarse spatial pressure.
3. **Run matched nonlinear controls.** Compare the current bottleneck to kernel or small-MLP
   reduced-rank encoders at 2/4/8/16 channels. Give hybrid models the same channel count and tune all
   families under nested validation.
4. **Resolve the Zerg signal.** Require repeated-seed and held-out-era improvement over the best
   equally sized continuous nonlinear code before accepting switching structure.
5. **Connect predictions to decisions.** In one matchup, freeze micro and compare a baseline macro
   controller with a controller given the predictive state. Measure commitment mistakes, resource
   loss, and paired-game win rate—not replay R² alone.
6. **Only after those gates, study partial observation.** Replace omniscient inputs with legal
   observations and evaluate state-estimation calibration. This is a possible second stage, not the
   current structural conclusion.

The go/no-go rule is concrete. Continue treating the state as continuous unless a discrete or
hybrid model beats an equally sized nonlinear continuous code across seeds, held-out games, and at
least one era transfer, while improving a downstream bot decision. Increase state dimension or
abandon a clean compact-state claim if new target families do not retain at least 90% of full-history
predictive improvement at a practical code size.

## Reproducibility and limitations

The complete extension is implemented in
[`scripts/run_temporal_analysis.py`](scripts/run_temporal_analysis.py), with causal utilities in
[`src/sc2_strategy/temporal.py`](src/sc2_strategy/temporal.py) and regression tests in
[`tests/test_temporal.py`](tests/test_temporal.py). Long stages write atomic race/fold checkpoints
and numerical libraries are capped at eight threads by default. Final CSVs and figures are listed in
[`outputs/analysis_manifest.json`](outputs/analysis_manifest.json). The README contains the clean
reproduction sequence and stage controls.

The principal limitations are: omniscient tracker input; protocol-dependent army and upgrade event
timing; a linear common decoder; representation complexity measured by output channels rather than
description length or training compute; professional-human selection bias; only two broad patch
eras; no uncertainty intervals over all hyperparameter searches; and omission of spatial tactics.
The predictive bottleneck is supervised by ten correlated targets, so its dimension can decrease or
increase when the target family, horizon, or loss changes.

## Concise answer: what should the thesis and bot model next, and why?

The thesis should model **a minimal continuous predictive state for a richer, multi-horizon set of
strategic commitments**, with an equally sized nonlinear continuous control used to test the small
Zerg switching signal. The bot should first consume that state as an online interface for predicting
production, expansion, technology, upgrades, and army commitments, then test whether those forecasts
improve macro responses. Eight target-aware coordinates currently preserve at least 95% of the
available held-out signal in every race, while discrete states lose information and hybrids have not
earned their extra complexity. Fog-of-war estimation and architecture choice should wait until this
expanded full-information state and its decision value are validated.
