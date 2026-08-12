# From forecast embedding to decision state in StarCraft II

**A trajectory study of professional play - updated 11 August 2026**

## Executive verdict

The previous study found an eight-dimensional, target-relative continuous representation that
nearly preserved the ability of a much larger history vector to forecast ten 120-second macro
commitments. The deeper tests here falsify the tempting interpretation of that object as a
strategic state for control.

The old eight-dimensional code is a good specialized forecast embedding, but it is not Markov- or
decision-sufficient. After conditioning on both players' subsequent macro commitments, it retains
only 31%-38% of the regularized full-history transition lift at 120-240 seconds. In histories where
the observed action has overlap, it agrees with the full-history reference on only 66.1% of the
signs of action-conditioned outcome contrasts and incurs 0.098 outcome-standard-deviation units of
proxy regret.

A richer decision-targeted continuous signature does much better. At 64 dimensions it retains
97.7%, 99.0%, and 102.8% of the full-history transition lift at 60, 120, and 240 seconds, preserves
essentially all action-conditioned outcome prediction, and agrees with the full-history reference
on 92.8% of observational action rankings. The result repeats in Terran, Protoss, and Zerg. But this
signature still fails a crucial state test: a learned update from the current code and both players'
next 30 seconds of macro actions reaches only R-squared .697 against the re-encoded next code,
compared with .912 from full history, and recursive rollout falls to .215 at 120 seconds. Small codes
are easier to update but too lossy for decisions.

The rate-distortion frontier also argues against a small finite strategic vocabulary. A 24-state
causal HMM uses about 4.2 symbol bits and less than 1 bit per update, but has large transition and
decision distortion. A 128-cell vector quantizer is no better. Continuous noisy and scalar-quantized
codes improve smoothly with rate; discrete and tested hybrid codes do not reveal a low-rate
decision-sufficient regime. The first tested channel to satisfy the declared transition, outcome,
action-ranking, and proxy-regret tolerances in every race has a **256-bit Gaussian-capacity upper
budget per 30-second state**. This is an observed operating point, not a lower bound on the unknown
intrinsic information.

**Hard conclusion:** current replay evidence supports a moderately sized, mostly continuous,
finite-horizon *decision signature*. It does not support a finite strategy lexicon, a hybrid
switching ontology, a causal value abstraction, or a recursively updateable compact Markov state.
The thesis should now learn a rate-constrained, recursively predictive, action-conditioned state
and validate it with randomized bot rollouts. The bot should not discard its rolling history yet.

## The object being tested

Let \(h_t\) be the information available through time \(t\), \(z_t=f(h_t)\) a compressed code,
\(a^1_{t:t+k}\) and \(a^2_{t:t+k}\) the two players' macro commitments, and \(y_{t+k}\) a joint
strategic transition or consequence. Three successively stronger equivalence notions matter:

1. **Forecast equivalence:** two histories yield the same prediction of a chosen future target
   under the behavior policy in the replay corpus.
2. **Action-conditional predictive equivalence:** for actions with observational support, two
   histories yield the same conditional distribution of joint transitions, consequences, and
   opponent responses.
3. **Decision or value equivalence:** histories can be merged without materially changing which
   action should be selected or the value achievable by a policy.

Only the first is established by the old commitment bottleneck. The second is what the new replay
tests can probe. The third is causal and cannot in general be identified from unrandomized
professional replays.

This distinction follows the primary literature. Predictive-state representations ground state in
multi-step, action-conditional predictions and require an update rule rather than a one-shot
forecast vector ([Littman and Sutton, 2001](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)).
MDP state abstraction and bisimulation instead preserve rewards/value and action-conditioned
transition behavior ([Li, Walsh, and Littman, 2006](https://thomasjwalsh.net/pub/aima06Towards.pdf);
[Ferns, Panangaden, and Precup, 2012](https://arxiv.org/abs/1207.4114)). Information-bottleneck and
rate-distortion views make the distortion function - here transition and decision loss - part of
the definition, so a count of latent channels is not an information measure
([Tishby, Pereira, and Bialek, 2000](https://arxiv.org/abs/physics/0004057)). Control-oriented work
likewise shows that seemingly strong mutual-information objectives need not preserve optimal
control ([Rakelly et al., 2021](https://proceedings.neurips.cc/paper/2021/hash/dd45045f8c68db9f54e70c67048d32e8-Abstract.html))
and that compression should be coupled to predictable dynamics and policy performance
([Eysenbach, Salakhutdinov, and Levine, 2021](https://papers.nips.cc/paper/2021/hash/e9f85782949743dcc42079e629332b5f-Abstract.html)).

The SC2 literature supplies large offline data and increasingly capable macro/world-model systems,
but does not settle the minimal-state question. AlphaStar Unplugged makes large-scale offline SC2
policy learning an explicit benchmark ([Mathieu et al., 2023](https://arxiv.org/abs/2308.03526));
full-game SC2 agents have used expert-derived macro actions to make control tractable
([Pang et al., 2019](https://aaai.org/papers/04691-on-reinforcement-learning-for-full-length-game-of-starcraft/));
and the recent StarWM preprint reports action-conditioned world prediction and policy refinement
under partial observation ([Zhang et al., 2026](https://arxiv.org/abs/2602.14857)). This project asks
a complementary structural question: how much of history must be retained before those models can
make the same strategically good decisions?

## Data and evaluation cohort

The source corpus comprises 3,649 professional games from nine 2019 and 2023-24 SC2EGSet
tournament packs plus 360 raw AlphaStar supplement replays; processing yields 4,006 valid games.
Exact URLs and SHA-256 hashes are in [`data/SOURCES.json`](data/SOURCES.json). The earlier structural
analysis used both eras and the AlphaStar games for policy-signature checks. The new decision-state
experiment deliberately uses recent 2023-24 professional games to avoid treating a balance-era
shift as a transition.

The decision cohort contains 30,900 cutoff rows from 1,825 games, 152 player nicknames, and 48 maps:

| Player race | Cutoff rows | Games | Distinct nicknames |
|---|---:|---:|---:|
| Protoss | 10,789 | 1,074 | 72 |
| Terran | 11,291 | 1,080 | 39 |
| Zerg | 8,820 | 923 | 42 |

Cutoffs are every 30 seconds from 180 through 480 seconds. A row is retained only when the entire
240-second outcome window is uncensored. Evaluation uses three game-grouped folds and race-specific
models. Opponent race, map, and exact cutoff time form the context. All preprocessing, feature
clipping, PCA, encoders, propensity models, and decoders are fit inside the training fold.

The data are omniscient tracker trajectories. This is intentional for the structural question: a
representation cannot be declared insufficient merely because a separate fog-of-war estimator is
weak. Nothing here establishes that the same code is observable from legal bot observations.

## History, actions, and consequences

### Candidate full history

The strongest practical reference is a 128-dimensional training-fold PCA of a 596-615-variable
joint history. The underlying vector contains, for both players:

- current, 30-, 60-, 90-, and 120-second snapshots of race-specific economy, production, tech,
  upgrades, army composition/value, and combat totals;
- direct macro commitments in the preceding 120 seconds; and
- cumulative game-to-date macro commitment counts and combat losses/damage.

Time-conditioned standardization removes predictable game-clock scale. Inputs are clipped to eight
training standard deviations. This clipping was added after a rare feature in one Terran fold
caused catastrophic PCA extrapolation; the unbounded result was an artifact, and the bounded result
is stable in all nine race/fold runs. Direct ridge regression on all 596-615 correlated variables is
worse than the regularized 128-dimensional reference, so `full_history_pca128` is the comparison
ceiling. It is still only the richest history represented by this dataset, not all strategically
relevant SC2 history.

### Both players' macro actions

For transition tests, each player's action is the ten-channel count of direct commitments during
the forecast interval: expansions, gas structures, ground/air production structures, technology,
defense, upgrades, and core/advanced/air army production. The decoder receives both players' action
vectors over the matching 60-, 120-, or 240-second horizon.

For action-choice diagnostics, these are composed into five nonexclusive own-player decisions over
the next 60 seconds:

- expand;
- add ground or air production;
- commit to technology or an upgrade;
- add static defense; and
- produce advanced or air forces.

These are probes, not an assumed exhaustive action ontology. Zerg has no separate production-start
event because larvae are its production mechanism, so that race/action pair is explicitly marked
unsupported rather than silently imputed.

### Strategic transitions and outcomes

The Markov target at 60, 120, and 240 seconds contains the next joint 17-variable macro state for
both players - workers, income, resources, supply, bases, production, tech, defense, upgrades,
army/economy/technology values, and army diversity - plus each player's interval army losses, army
kills, and economic damage.

The action-conditioned outcome target adds opponent commitments during seconds 60-120, changes in
army, total-resource, worker, and base advantage at 120 and 240 seconds, army and economic trade at
both horizons, and eventual win. The seven 240-second/win variables define the action-ranking
diagnostic. This materially broadens the old ten commitment targets without pretending to cover
positioning, attacks, retreats, scouting, or micro.

## Representations compared

All codes receive the same ridge decoder and context. The main candidates are:

- the old self-only 8D commitment forecast code;
- joint-player commitment codes at 4, 8, and 16 dimensions;
- decision-targeted continuous codes at 4, 8, 16, 32, and 64 dimensions;
- the current joint snapshot (116-121 variables);
- 8D decision code plus 64 generic history PCA coordinates;
- the 128D regularized full-history reference; and
- uncompressed joint history as a diagnostic.

The decision code is learned from a 128D general-history base. Training-fold linear heads predict
multi-horizon joint transitions/outcomes, the observed behavior action, and outcomes separately in
the action/no-action strata. PCA then compresses the concatenated predictive signature. The
stratified heads preserve observationally decision-relevant distinctions; they do not estimate
interventions.

## Results

### 1. The old compact forecast code is not Markov sufficient

![Markov sufficiency](outputs/figures/decision_markov_sufficiency.png)

The transition decoder conditions on both players' subsequent macro actions. Values below are
means across races and folds; "retained lift" is improvement over context divided by the
128D full-history improvement.

| Representation | Dimensions | 60s R-squared / lift | 120s R-squared / lift | 240s R-squared / lift |
|---|---:|---:|---:|---:|
| Context + actions | 0 | .539 / 0% | .544 / 0% | .504 / 0% |
| Old self commitment code | 8 | .586 / 34.3% | .568 / 31.1% | .515 / 37.9% |
| Joint commitment code | 16 | .614 / 54.7% | .584 / 51.2% | .522 / 62.9% |
| Decision code | 8 | .621 / 60.0% | .597 / 68.1% | .529 / 83.0% |
| Decision code | 16 | .647 / 79.3% | .611 / 86.9% | .534 / 100.6% |
| Decision code | 32 | .663 / 91.2% | .619 / 96.2% | .535 / 105.8% |
| Decision code | 64 | .672 / 97.7% | .621 / 99.0% | .534 / 102.8% |
| Current joint snapshot | 116-121 | .667 / 93.9% | .617 / 93.9% | .529 / 87.7% |
| Full history PCA | 128 | .675 / 100% | .621 / 100% | .533 / 100% |

The old code leaves .317, .177, and .069 Gaussian residual bits per target relative to the
full-history decoder at 60, 120, and 240 seconds. These are not huge absolute quantities, but the
lost signal is most of the history-dependent lift at the horizons where the state is supposed to
matter. Calling that code a Markov state is untenable.

The 64D decision code is near the regularized reference on this finite-horizon test in every race:
60-second retained lift is 97.9% Protoss, 97.3% Terran, and 98.0% Zerg. The remaining NLL gap is
about .024 bits per transition target. At 240 seconds some codes exceed 100% because the
full-history lift is small and the target-aware code regularizes the decoder; this is not evidence
of supernatural sufficiency.

### 2. Outcome forecasting is easier than preserving action rankings

![Decision sufficiency](outputs/figures/decision_sufficiency.png)

Action-conditioned outcome R-squared rises from .116 for the old 8D code to .160, .171, .177, and
.178 for decision codes of 8, 16, 32, and 64 dimensions. The full-history reference reaches .178.
The current joint snapshot reaches .183, apparently beating the reference.

That apparent win is a warning: aggregate outcome prediction does not imply decision sufficiency.
The current snapshot agrees with the full-history reference on only 71.5% of action-contrast signs
and incurs .071 SD proxy regret. The 64D decision code reaches 92.8% sign agreement, correlation
.971, and .0047 SD proxy regret. The old forecast code reaches 66.1%, .479, and .098 respectively.

| Representation | Outcome R-squared | Contrast correlation | Sign agreement | Proxy regret (outcome SD) |
|---|---:|---:|---:|---:|
| Old self commitment 8D | .116 | .479 | 66.1% | .098 |
| Joint commitment 16D | .147 | .553 | 69.2% | .084 |
| Decision 8D | .160 | .568 | 69.5% | .081 |
| Decision 16D | .171 | .671 | 73.9% | .059 |
| Decision 32D | .177 | .841 | 82.5% | .027 |
| Decision 64D | .178 | .971 | 92.8% | .0047 |
| Current joint snapshot | .183 | .502 | 71.5% | .071 |
| Full history PCA reference | .178 | 1.000 | 100% | 0 |

This is the central positive result: decision-relevant distinctions in the measured history are
compressible, but to tens of continuous coordinates rather than the old eight-coordinate forecast
state.

### 3. The action-ranking result is observational, not causal

For each binary decision, separate outcome models are fit in the action and no-action strata. Their
predicted contrast is compared with the analogous full-history model only where a full-history
logistic propensity is between .1 and .9. Average overlap is 59.4% of test rows.

Overlap is highly action-dependent. Defense has 49%-94% overlap and production 82%-86%, while
advanced-force commitments have only 17% Protoss, 29% Terran, and 13% Zerg overlap. Propensity AUC
for the latter is .93-.96: professionals make those commitments in very distinguishable histories.
Those regions cannot support broad comparisons, and Zerg production is not estimable at all.

Even inside overlap, matching on measured history does not eliminate unobserved tactical state,
player intent, simultaneous opponent choices, or selection induced by survival to a cutoff.
Propensity restriction is a common balancing device
([Rosenbaum and Rubin, 1983](https://academic.oup.com/biomet/article-abstract/70/1/41/240879)),
but here it only limits extrapolation. Offline RL theory likewise warns that aggregation and data
coverage jointly determine what can be evaluated
([Jia et al., 2024](https://proceedings.mlr.press/v247/jia24a.html)). Therefore:

- `q_contrast`, `q_sign_agreement`, and `q_proxy_regret` are fidelity to a full-history
  **observational reference**;
- they are not estimates of causal action value, policy regret, or win-rate improvement; and
- the 64D code may preserve professional selection biases perfectly and still choose the wrong
  action under intervention.

### 4. Information complexity favors a continuous frontier

![Rate-distortion frontier](outputs/figures/decision_rate_distortion.png)

The information comparison starts from the same fold-trained 64D decision signature and evaluates:

- additive Gaussian channels at nominal capacities of 1-256 bits;
- scalar-quantized continuous coordinates, reporting the sum of marginal entropies as an upper
  bound;
- vector quantization with K=2 through 128, reporting empirical symbol entropy;
- causal hard HMMs with K=4, 8, 16, and 24; and
- vector-quantized modes plus quantized continuous residuals.

This replaces latent channel count with an explicit rate axis. Rates are not all equally tight:
the Gaussian values are capacity budgets, scalar/hybrid values are factorized entropy upper bounds,
and VQ/HMM values are empirical symbol entropies. They are labeled as such in
[`decision_rate_distortion.csv`](outputs/tables/decision_rate_distortion.csv).

| Family/model | Mean rate bits | Update bits | Transition R-squared | Outcome R-squared | Sign agreement | Proxy regret SD |
|---|---:|---:|---:|---:|---:|---:|
| Causal HMM, K=24 | 4.22 | .98 | .573 | .120 | 66.2% | .098 |
| Vector quantizer, K=128 | 6.64 | 1.89 | .582 | .119 | 64.6% | .106 |
| Gaussian continuous | 64 upper | - | .632 | .156 | 79.6% | .036 |
| Quantized continuous, 32 x 2 bits | 64 upper | 49.7 | .633 | .166 | 77.8% | .044 |
| Gaussian continuous | 128 upper | - | .661 | .172 | 87.5% | .014 |
| Quantized continuous, 64 x 2 bits | 128 upper | 106.7 | .641 | .167 | 82.9% | .027 |
| Quantized continuous, 64 x 3 bits | 192 upper | 163.8 | .656 | .174 | 87.2% | .016 |
| Gaussian continuous | 256 upper | - | .671 | .178 | 92.2% | .0054 |
| Unquantized decision code | unbounded | - | .672 | .178 | 92.8% | .0047 |

The declared useful-distortion point requires 95% of full-history 60-second transition lift, 90%
of full-history action-outcome lift, sign agreement at least 90%, and proxy regret at most .05 SD.
The 256-bit Gaussian channel is the first tested code meeting all four in every race. No tested
finite code at or below 192 upper-bound bits does.

This does **not** prove that SC2 strategy intrinsically requires 256 bits. The encoder and coding
families are limited, the Gaussian number is a capacity calculation rather than measured mutual
information, the full-history reference is itself lossy, and a better entropy model could lower
rate. The warranted statement is a bracket: a useful finite approximation exists at the tested
256-bit operating point, while the tested 4-7 bit vocabularies and sub-200-bit codes do not meet the
chosen decision tolerance.

### 5. The code is not recursively updateable as currently defined

![Recursive update](outputs/figures/decision_recursive_update.png)

A ridge transition model predicts the conditional mean of \(z_{t+30}\) from \(z_t\),
map/matchup/time context, and both players' observed 30-second macro actions. It is then rolled
recursively to 60 and 120 seconds using the actual subsequent macro actions, so failure is not due
to having to forecast those actions. This tests open-loop transition closure; a future filtering
update that also consumes newly observed state could be easier, but would no longer show that
\(z_t\) and actions alone are Markov sufficient.

| Code | 30s one-step R-squared | 60s recursive | 120s recursive |
|---|---:|---:|---:|
| Decision 4D | .888 | .765 | .647 |
| Decision 8D | .844 | .692 | .567 |
| Decision 16D | .808 | .622 | .446 |
| Decision 32D | .742 | .515 | .310 |
| Decision 64D | .697 | .453 | .215 |
| Full history -> next code | .912 | not rolled | not rolled |

The inverse dimension pattern is revealing. Coarse codes are predictable because they erase the
hard distinctions; the 64D code preserves decision distinctions but cannot reconstruct its next
value from itself and macro actions nearly as well as full history. Recursive error compounds
rapidly. A nonlinear updater could improve on this linear test, so the correct claim is not that no
recursive representation can exist. It is that **this learned code has not demonstrated recursive
sufficiency and cannot safely replace memory in a controller**.

## How this changes the earlier structural result

The earlier analyses remain useful negative controls:

- static mixtures and causal HMM sweeps through 24 states did not reveal a small finite vocabulary;
- persistent HMM regimes existed, but discrete performance improved with K and looked like
  quantization of a continuum;
- generic PELT change points were weakly or negatively aligned with direct commitments and were
  sensitive to scaling;
- unsupervised history required 64-128 PCA coordinates for 90%-95% forecast lift;
- the old 8D commitment-relative code transferred across races, matchups, and the 2019/recent era
  split for its original target; and
- a small Zerg switching-plus-continuous gain did not beat a matched continuous model at equal
  information rate and is not supported as an ontology by the new analysis.

The correction is conceptual. Eight coordinates are enough to answer one forecast question, not
enough to be the state on which a macro policy should act. Robustness of the old forecast task does
not imply robustness of decision sufficiency. The new decision conclusions replicate across all
three races and held-out games, but have not yet been repeated across eras because action overlap
would become even harder to interpret under changed balance and metagame.

## What formulations are not supported

1. **The ten original commitments define strategy.** They were useful probes, not a sufficient
   control target. Broad joint state, opponent response, combat, economic, and win outcomes expose
   distinctions they discard.
2. **A good forecast embedding is a state.** The old z8 fails action-conditioned transition and
   action-ranking tests.
3. **The current snapshot is enough.** It predicts aggregate outcomes well but preserves action
   rankings poorly.
4. **A small finite strategic vocabulary.** K=24 HMMs and K=128 vector quantizers remain far from
   the decision frontier.
5. **A discrete-plus-small-residual hybrid is required.** Tested hybrids track their continuous
   residual capacity and do not dominate continuous codes at comparable rate.
6. **Persistence proves statehood.** Low HMM update entropy coexists with high decision distortion.
7. **The 256-bit point is a fundamental minimum.** It is only the first tested operating point
   meeting declared tolerances, under heterogeneous upper-bound rate estimates.
8. **Replay matching identifies counterfactual action value.** It does not remove unmeasured
   confounding or simultaneous strategic response.
9. **The current z64 can be advanced online without history.** The recursive test rejects that use.
10. **A particular neural architecture follows from the evidence.** The structural objective is
    clearer now; the architecture remains open.

## Supported equivalence relation

Within the 2023-24 professional corpus, define two histories as approximately equivalent only if
they share race/map/time context and their decision signatures yield nearly the same conditional
distribution of:

- next joint macro state and combat consequences at 60, 120, and 240 seconds, given both players'
  supported macro commitment sequences;
- opponent macro response during seconds 60-120; and
- the full-history model's supported action-conditioned outcome contrasts.

At the chosen tolerances, the 64D continuous signature is an empirical approximation to this
relation. This relation is **finite-horizon, target-relative, corpus-relative, and observational**.
It is not proven policy-independent, causal, value-preserving, or recursively closed. Histories
outside propensity overlap, other patches, illegal-to-observe information, spatial/tactical
differences, and actions absent from the corpus are not covered.

## Minimal controlled experiment

StarCraft II and a controllable full-game bot are not installed in this workspace. Installing the
client alone would not supply cloneable replay states, a macro controller, or an opponent portfolio,
so a meaningful intervention was not tractable during this analysis. A tiny scripted minigame would
not resolve the full-game macro question.

The minimum useful controlled dataset should be generated by one instrumented bot in one fixed
matchup:

1. Freeze scouting, micro, build execution, and tactical policy.
2. Define explicit eligibility rules at 30-second decision ticks from 3-8 minutes.
3. Randomize among legal versions of expand, production, tech/upgrade, defense, advanced force, and
   a no-change baseline; log the random propensity.
4. Run across a fixed set of maps and opponent bots, including opponents with distinct macro
   responses. Record joint 30/60/120/240-second transitions, combat/economic consequences, and win.
5. Learn the compressed recursive state on one set of opponents/seeds and test transition,
   action-value, and policy fidelity on held-out opponents/seeds.

The intervention should be sequential rather than a single opening label. Randomization must occur
only among eligible actions to avoid comparing impossible choices, and the state learner must not
receive post-treatment observations. This would identify local action effects for the randomized
bot/opponent distribution, not universal human strategy.

The direct strength test is then a paired A/B tournament with identical micro and execution:

- **A:** the current baseline macro selector;
- **B:** a selector using the rate-constrained recursive decision state and its action-conditioned
  model.

Pair maps, opponents, and random seeds where the environment permits. Primary endpoints are win
rate and Elo; secondary endpoints are lost value from macro commitment mistakes and calibration of
120/240-second consequences. Roughly 1,568 independent games per arm detects a five-percentage-point
change around 50% win rate at 80% power and two-sided 5% significance; paired analysis or sequential
testing can reduce the requirement. This A/B result, not replay R-squared, is the most direct
demonstration of increased playing strength.

## Thesis and implementation recommendation

### Thesis problem

> Learn the minimum-rate recursively updateable representation of SC2 history that preserves
> action-conditioned transition and value distinctions under supported interventions, and measure
> the rate required to keep policy regret below a declared tolerance.

The scientific contribution is the separation of forecast sufficiency, predictive-state closure,
and value-preserving abstraction in a long-horizon multi-agent domain. The key empirical question
is whether the tension seen here - low-dimensional codes are updateable but decision-lossy, while
decision-faithful codes are hard to update - is fundamental or is resolved by learning the state
and transition jointly.

Architecture should follow that test. Reasonable competing implementations include continuous
recurrent state-space models, vector-quantized recurrent states, and switching-continuous models,
all trained at matched estimated rate. Each must predict both players' actions/responses and joint
consequences, expose a recursive update, and be evaluated by action-ranking/policy distortion. A
hybrid earns its mode variable only if it improves the rate-distortion frontier and controlled
policy performance.

### What to implement next

1. Add an online state API that currently retains the 120-second rolling buffer plus cumulative
   commitments/combat summaries and recomputes the 64D reference signature every 30 seconds.
2. Implement a jointly trained recursive encoder/update model and entropy model. Sweep actual
   estimated conditional rate \(H(Z_t\mid Z_{t-1},A_{t-1})\), not channel count.
3. Add nonlinear continuous, quantized, discrete, and hybrid models at the same rate budgets and
   evaluate one-step, recursive 120-second, transition, and action-ranking distortion together.
4. Build the one-matchup randomized macro-action harness and collect the minimal intervention data.
5. Train a conservative action selector only on supported actions, then run the paired A/B bot
   tournament.
6. Study fog-of-war state estimation only after the full-information recursive/control test passes.

## Reproducibility and limitations

The new analysis is implemented in
[`scripts/run_decision_state_analysis.py`](scripts/run_decision_state_analysis.py) and
[`src/sc2_strategy/decision.py`](src/sc2_strategy/decision.py), with regression tests in
[`tests/test_decision.py`](tests/test_decision.py). Long stages use atomic race/fold checkpoints and
cap numerical libraries at eight threads by default. Final data are in the seven
[`decision_*.csv`](outputs/tables/) tables and four figures listed by
[`outputs/analysis_manifest.json`](outputs/analysis_manifest.json).

Principal limitations are omniscient nonspatial tracker data; observational behavior-policy
selection; concurrent/compositional actions; protocol-dependent event timing; a regularized linear
full-history reference; no nonlinear recursive-update control; recent-era-only decision analysis;
heterogeneous rate estimators; and omission of scouting, positioning, tactics, and micro. These make
the conclusions deliberately narrower than a claim about the true minimal state of all SC2.

## Hard answer

- **What equivalence relation is supported?** Approximate finite-horizon, behavior-policy-relative
  equality of action-conditioned joint macro transition, opponent-response, and consequence
  distributions within measured overlap. Not causal bisimulation or value equivalence.
- **Discrete, continuous, hybrid, or finitely approximable?** The measured frontier is mostly
  continuous. No finite vocabulary or hybrid advantage is supported. It is finitely approximable
  at useful observational regret; 256 nominal Gaussian-capacity bits is the first tested point
  meeting all declared tolerances, not a proven minimum.
- **Is it recursively updateable?** No useful compact code tested is both decision-faithful and
  recursively sufficient. The 64D code is not safely updateable from itself with the tested model;
  it must currently be re-encoded from retained history.
- **What can a competitive bot safely forget?** For one-shot full-information macro prediction in
  supported recent-game contexts, most detail in the 596-615-variable candidate history can be
  compressed to the 64D signature with small measured distortion. The bot cannot yet forget the
  rolling history/cumulative summaries needed to recompute it, nor spatial, tactical, fog-of-war,
  opponent-policy, off-support, or older-history information that was never tested.
- **What next experiment most directly demonstrates strength?** Randomize eligible macro actions
  in one controlled matchup to learn identifiable action-conditioned dynamics, then run a paired
  win-rate/Elo A/B tournament between the unchanged baseline and the same bot using the learned
  recursive state selector.
