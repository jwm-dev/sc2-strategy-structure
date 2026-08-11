# Strategic behavior in real StarCraft II

**Empirical investigation and research recommendation — 11 August 2026**

## Executive answer

The data do not support treating an SC2 game as one member of a small, stable catalogue of
strategies. At a fixed time, professional play mostly occupies a moderately high-dimensional
continuum of economy scale, production capacity, technology, and army composition. Hard clusters
are weak at race level and often reduce to an unbalanced “early pressure versus developed macro”
split within a matchup.

There is nevertheless exploitable structure. A player's current continuous macro state predicts
how their army/economy/technology allocation will change over the next 120 seconds, generalizes
across the 2019 and 2023–24 eras, and strongly outperforms a hard-regime representation. Future
resource allocation also has three reusable *local motifs*—army-heavy, economy-heavy, and a rare
technology pulse—but these are better viewed as soft short-horizon modes than as identities for a
whole game. Sparse opening milestones nearly saturate an omniscient state forecast at 3–4 minutes;
by 6 minutes, a longer-lived belief about the current state is needed.

**Recommendation:** pursue an **opponent-conditioned predictive strategic belief under fog of
war**. The bot should maintain a calibrated distribution over the opponent's hidden continuous
macro state and next-120-second allocation, optionally using the three allocation motifs as soft
mixture components. It should optimize the value of counter-actions under that uncertainty. Do
not make build-order classification, player identification, or end-to-end imitation the thesis.

This is a defensible applied AI master's thesis and a plausible competitive-bot contribution:
the scientific object is representation and prediction under endogenous partial observation;
the practical output is an online signal for scouting, defensive commitment, greed, and technology
counters.

## What was measured

### Corpus

The analysis acquired nine complete tournament packs for the selected eras rather than selecting
visually interesting games. The exact URLs and SHA-256 hashes are in
[`data/SOURCES.json`](data/SOURCES.json).

| Corpus | Valid 1v1 games | Analytic games | Role in the study |
|---|---:|---:|---|
| 2019 professional tournaments | 1,581 | 1,579 | older-era replication and transfer |
| 2023 professional tournaments | 1,228 | 1,228 | primary recent-human sample |
| 2024 professional tournaments | 837 | 835 | primary recent-human sample |
| AlphaStar Battle.net supplement | 360 | 350 | paired learned-bot/human signatures |

The archives contain 3,649 professional trajectory files; three non-1v1/invalid records are excluded
before the game table. The human data come from
[SC2EGSet](https://doi.org/10.1038/s41597-023-02510-7) and its
[public dataset repository](https://huggingface.co/datasets/Kaszanas/SC2EGSet). The learned-agent
games are the raw replay supplement to the
[AlphaStar Nature paper](https://www.nature.com/articles/s41586-019-1724-z). Raw replays were
decoded with Blizzard's [s2protocol](https://github.com/Blizzard/s2protocol). There are 4,006
game rows in the compact corpus, 8,012 player rows, 179,908 fixed-interval snapshots, and
2,680,374 milestone events. Short or malformed games remain auditable in the game table but are
excluded from trajectory analyses. See the generated
[`corpus_summary.csv`](outputs/tables/corpus_summary.csv).

### Representation and tests

Snapshots were reconstructed every 30 seconds through 20 minutes from tracker and score events.
The strategic state includes 26 macro variables—workers, collection, current resources, supply,
army/economy/technology investment and investment in progress, bases, gas, production, technology,
defense, upgrades, and army-type entropy—plus race-specific completed combat-unit counts. Camera,
command, selection, control-group, and camera-distance features were kept separate as mechanics.
Temporary effects, dummy units, and mode duplicates were canonicalized or removed.

No single structural assumption was used as the test. The analysis compared:

- PCA dimension and covariance-matched unimodal Gaussian nulls;
- K-means over 2–8 clusters, plus bootstrap adjusted Rand stability;
- fixed six-regime, 90%-variance PCA, full continuous, 60-second history, and player-identity
  representations on the same forecast task;
- within-era game-grouped five-fold validation and direct 2019 ↔ 2023–24 transfer;
- whole state versus budgets of 5, 10, 20, or 50 milestone cues;
- strategy, opening, and mechanics signatures under random and held-out-tournament validation.

The prediction target is the signed-log change, 120 seconds later, in army, economy, and technology
investment, worker count, and base count. Reported multivariate R² is variance weighted. Every
within-era forecast baseline includes race/match context, tournament, and normalized game time;
all folds keep a game wholly in train or test. The full implementation is in
[`scripts/run_analysis.py`](scripts/run_analysis.py).

## Results

![Strategic state dimension and cluster diagnostics](outputs/figures/structure_diagnostics.png)

### 1. Strategic state is continuous and only moderately compressible

At 360 seconds in 2023–24, 80% of standardized variance required 18 Terran, 19 Protoss, and 16
Zerg components out of 40, 41, and 37 nonconstant features. Ninety percent required 24, 24, and
21. The first component explained only 17.6%, 19.0%, and 17.6%; its largest loadings mostly express
overall economic scale. Later components separate army, technology, and composition. Results at
240 and 480 seconds are similar, and 2019 is not qualitatively different
([dimension table](outputs/tables/dimensionality.csv),
[loadings](outputs/tables/pca_loadings.csv)).

Race-level clustering is correspondingly weak. At six minutes, the best observed silhouettes were
0.120 Terran, 0.120 Protoss, and 0.182 Zerg. Covariance-matched single-Gaussian nulls achieved
0.099, 0.106, and 0.102, leaving excess separation of only 0.020, 0.014, and 0.081. Stability alone
does not rescue this: a stable K-means cut can partition one elongated cloud. The 2019 conclusions
replicate, with Zerg again showing the most non-Gaussian structure
([cluster diagnostics](outputs/tables/clusterability.csv)).

Conditioning on matchup exposes stronger *local* branching, not universal strategies. Recent
Zerg-versus-Terran has silhouette 0.355 versus a null mean of 0.117; Zerg-versus-Protoss is 0.308
versus 0.114. In ZvT, however, the split is 11.3% versus 88.7%. The minority has 36.9 workers and
2.47 bases at six minutes, versus 59.9 workers and 3.04 bases in the majority, invests more in
gas-heavy army, and occurs in much shorter games. This is consistent with early roach/ravager-style
pressure versus developed macro, not two persistent strategy identities. Cluster win rates are
almost identical, further arguing against reading the labels as intrinsic quality
([matchup diagnostics](outputs/tables/clusterability_matchup.csv),
[profiles](outputs/tables/cluster_profiles_matchup.csv)).

### 2. Short-horizon allocation has reusable motifs

The positive investment added over the next two minutes was normalized to army/economy/technology
shares. Three coarse motifs recur in both eras with high bootstrap stability (adjusted Rand
0.93–0.98): army-heavy, economy-heavy, and technology-heavy. In 2023–24, army and economy modes
each cover roughly 43–53% of windows; technology pulses cover only 4–6%. Zerg shows the clearest
departure from a matched Gaussian null (silhouette excess 0.136); Terran and Protoss are modest
(0.038 and 0.046). The simplex geometry and quantized score statistics also help create corners.

The justified claim is therefore not “SC2 has three strategies.” It is that macro policy repeatedly
moves through a few recognizable allocation directions embedded in a continuous state. These are
useful prediction heads or mixture components, not hard game labels
([motif tests](outputs/tables/allocation_motifs.csv),
[centers and frequencies](outputs/tables/allocation_motif_centers.csv)).

### 3. Continuous state predicts policy better than discrete regimes

![Policy prediction and its change through game time](outputs/figures/predictive_state.png)

Mean grouped-CV R² for the next-120-second allocation target is:

| Representation | Terran | Protoss | Zerg |
|---|---:|---:|---:|
| Time/match/tournament context | .067 | .068 | .136 |
| Context + six hard regimes | .091 | .088 | .161 |
| Context + PCA retaining 90% variance | .186 | .191 | .272 |
| Context + full continuous state | **.248** | **.238** | **.315** |
| Full state + 60-second change | .250 | .242 | .324 |
| History + player identity | .248 | .238 | .321 |

The full state beats six labels by .150–.157 R² and the 90%-variance bottleneck by .043–.062.
A simple ridge model already extracts this signal. One additional state difference gives at most
.009, and identity gives no conditional gain. This does not imply that memory is useless under fog
of war—there it is required to reconstruct hidden state—but it does reject architecture-first claims
that long action history or a player embedding is the key when current state is available. Fold-level
values are in [`future_prediction.csv`](outputs/tables/future_prediction.csv).

The representation is not merely memorizing one patch era. Training on 2019 and testing directly on
2023–24 gives full-state R² .231 Terran, .183 Protoss, and .281 Zerg; reversing eras gives .240,
.221, and .263. Full continuous state wins every race/direction over hard regimes and PCA
([cross-era table](outputs/tables/cross_period_prediction.csv)). Predictability is strongest around
the opening: at 180 seconds full-state R² is .313/.281/.235 for T/P/Z. It falls to
.127/.094/.132 at 480 seconds as interaction, losses, positioning, and tactics—omitted here—matter
more ([time table](outputs/tables/early_predictability.csv)).

### 4. Early observations are useful, but a static opening label expires

![Opening cues, human signatures, and AlphaStar signatures](outputs/figures/early_cues_and_signatures.png)

At three minutes, the 20 most variable milestone counts obtain R² .301 Terran, .312 Protoss, and
.254 Zerg, essentially matching or slightly exceeding the contemporaneous full-state values
.313/.281/.235. At four minutes they retain .141/.270/.234 versus .168/.288/.267. At six minutes,
even 50 cues fall to .150/.129/.107 versus .180/.158/.194 for current state. Openings are therefore
highly informative early; continuing inference must track what happened afterward
([cue-budget table](outputs/tables/milestone_cue_predictability.csv)).

This is an **omniscient upper bound**, not a deployable scouting result: replay milestones include
events whether or not the opponent saw them. It motivates the next experiment, but does not show
that 20 actual sightings are sufficient.

### 5. Policy signatures exist, but mechanics dominate identity

For the 12 most-sampled players of each race (chance .083), held-out-tournament identity accuracy
from six-minute strategic state is .172 Terran, .131 Protoss, and .181 Zerg; opening milestones give
.219/.140/.192. Mechanics give .734/.614/.567. Adding strategic state to mechanics does not help.
Players have reusable strategic preferences, but identity is chiefly a mechanical fingerprint and
does not improve next-policy forecasts once state is known
([player table](outputs/tables/player_signatures.csv)).

In paired AlphaStar Battle.net games, strategic state distinguishes bot from its human opponent at
AUC .761 by three minutes and .875 by eight minutes. Mechanics separate them perfectly at every
cutoff. This establishes that a learned agent can have an exploitable policy signature, but the
mechanical result is a confound rather than a strategic discovery, and 2019 AlphaStar is not a proxy
for today's competition bots ([bot table](outputs/tables/bot_signature.csv)).

Finally, omniscient state predicts eventual winner only weakly at three minutes (AUC .570), reaching
.716 at six and .789 at eight. Early “who wins?” is thus a poorer learning target than “what will the
opponent invest in next?” ([win table](outputs/tables/win_predictability.csv)).

## Tempting formulations not supported

1. **A finite global strategy taxonomy.** Weak race-level separation, stronger but unbalanced
   matchup-specific branches, and much better continuous forecasts contradict it.
2. **An extremely low-dimensional strategic manifold.** Sixteen to nineteen components are needed
   for 80% variance at six minutes; aggressive PCA also loses forecast signal.
3. **Build order as a game-long state.** Milestones are excellent opening cues but decay markedly by
   six minutes. A bot needs a state estimate that updates after the opening.
4. **Player identity as the main conditioning variable.** Strategic identity is modest and adds no
   forecast value after current state; mechanical identity is strong but not the target.
5. **A single hard policy mode.** Army/economy/technology motifs are real output directions, yet two
   common modes overlap and rare technology pulses occupy only a few percent of windows. Use soft
   probabilities and continuous magnitudes.
6. **Early win prediction as the research objective.** It is weak even with forbidden omniscient
   information and gives a bot less actionable detail than allocation and hidden-tech forecasts.
7. **A large sequence architecture as the contribution.** With full state, a linear model captures
   substantial transferable signal and recent history adds little. Model complexity should be
   earned by the partial-observation benchmark.

These are negative results about the measured macro-strategic state, not proofs about every meaning
of “strategy.” Spatial tactics, army positioning, multi-pronged intent, and control are intentionally
outside this representation.

## Recommended research problem

### Thesis question

> Can a calibrated belief over an opponent's hidden continuous macro state and short-horizon
> allocation predict policy under real fog of war across unseen opponents and patches, and does
> acting on that belief improve competitive win rate over build-order and last-seen-state baselines?

The estimator receives only legal bot observations: timestamped sightings, observed upgrades and
structures, deaths, map/scout coverage, negative evidence (“this location was seen and empty”), and
the bot's own actions. It outputs:

- a distribution over hidden workers, bases, production, technology, and coarse army composition;
- calibrated hazards for important unseen milestones;
- a distribution over next-120-second army/economy/technology allocation;
- uncertainty and, optionally, soft probabilities of the three allocation motifs.

The architecture is deliberately not fixed. Start with last-seen plus tech-tree constraints, linear
state-space, gradient-boosted, and small recurrent/attention baselines. A neural filter, transformer,
or world model is justified only if it improves held-out calibration and decision value. This
positions the work against classic SC2
[Bayesian build-order recognition](https://arxiv.org/abs/1111.3735), hidden-state work such as
[StarCraft Defogger](https://arxiv.org/abs/1812.00054), replay macro prediction
[models](https://arxiv.org/abs/2110.05343), offline-agent resources such as
[AlphaStar Unplugged](https://arxiv.org/abs/2308.03526), and the 2026
[StarWM world model](https://arxiv.org/abs/2602.14857). The contribution is not “the first SC2 world
model”; it is a calibrated, opponent-conditioned strategic belief tied to competitive decisions.

### Why this is scientifically interesting

SC2 makes observation endogenous: the agent chooses what to scout, and missing information may mean
either “not present” or “not observed.” The opponent is adaptive, the dynamics change with patches,
and strategically equivalent states can have different unit-level histories. This creates a compact
test bed for three general questions:

- whether predictive equivalence, rather than human labels, yields a useful policy representation;
- how discrete motifs and continuous state should coexist in a partially observed multi-agent model;
- whether better calibrated prediction causes better decisions, rather than only better replay fit.

The empirical results supply nontrivial hypotheses: a continuous belief should beat hard classes;
opening event compression should work early but not late; opponent identity should help mainly when
the observed state is uncertain; and the largest initial opportunity is matchup-specific pressure
detection, especially ZvT/ZvP.

### How it can improve a competitive bot

The prediction is actionable at the time scale where macro choices are still reversible. A bot can:

- distinguish pressure from macro and choose workers, defenses, production, or greed accordingly;
- schedule a scout when the expected value of resolving army-versus-tech uncertainty exceeds its
  cost;
- pre-position or select composition against predicted investment rather than a brittle build label;
- retain a safe response when uncertainty is high, with hysteresis to prevent policy thrashing;
- adapt faster to a recurring bot signature while retaining a population prior for unseen opponents.

The offline ceiling is meaningful but not a promised win-rate gain. That claim must come from paired
games. Current public SC2 research interfaces establish the observation/action setting
([SC2LE](https://arxiv.org/abs/1708.04782)); current community-bot replays should be acquired through
the authenticated [AI Arena data API](https://aiarena.net/wiki/data-api/) or generated locally.

## What to implement next

1. **Choose one competitive matchup, preferably Terran bot versus Zerg.** The observed ZvT branch is
   the clearest pressure/macro case and keeps a master's scope credible.
2. **Create the legal-observation benchmark.** Install the official SC2 client/replay dependencies,
   replay recent professional and AI Arena games through the API, and record only each player's
   visible observations plus scout-coverage masks. Do not train from tracker omniscience at input.
3. **Define leakage-safe targets and splits.** Retain the 120-second allocation target; add hidden
   tech/production milestone hazards. Hold out opponents/bots, tournaments, maps, and patch periods.
4. **Benchmark representations before architectures.** Compare build-order labels, K-means/HMM
   regimes, last-seen tech-tree constraints, continuous filters, and soft motif mixtures. Report
   R²/MAE plus NLL or CRPS, Brier score, calibration error, and prediction by game minute.
5. **Build a small response portfolio.** Implement macro, anti-pressure, anti-tech, and emergency
   defense policies behind a risk-aware selector. Freeze micro so the strategic ablation is clean.
6. **Run causal online evaluation.** Use paired seeds/maps/opponents and bootstrap confidence
   intervals. Compare no belief, hard build label, continuous belief, motif head, identity prior, and
   uncertainty-aware scouting. Primary outcomes are win rate/Elo and resource loss from wrong
   commitments; offline accuracy is secondary.

The go/no-go criterion should be set before model expansion: on held-out opponents and a later patch,
the belief must beat the best hard-label baseline in calibration and next-policy prediction, then
produce a statistically credible paired-game improvement. If it predicts well but does not improve
decisions, the thesis result is still scientifically useful—but the competitive bot should not carry
the added complexity.

## Limitations and claim boundary

- SC2EGSet tracker data and this AlphaStar parsing are omniscient. The study establishes a target and
  information ceiling, not real fog-of-war performance.
- The human corpus is professional tournament play, not the ladder population; 2023–24 is “recent”
  relative to this dataset, not necessarily the current 2026 balance patch.
- AlphaStar supplies only one 2019 learned-agent family. No conclusion about current AI Arena bot
  diversity follows from it.
- Macro state omits positions, tactical engagements, active scouting coverage, cooldowns, and many
  action-intent details. Forecast decay later in the game likely reflects these omissions.
- K-means and a covariance-matched Gaussian null diagnose obvious compact clusters; they cannot prove
  unimodality or exclude nonlinear local geometry.
- The results are observational. Cross-era transfer reduces, but does not eliminate, patch, map,
  selection, and opponent confounding.

Within those boundaries, the conclusion is strong enough to act on: **model strategy as a
continually updated predictive belief with soft local motifs, not as a one-time discrete label.**
