# Learning a strategic belief state in live StarCraft II

**A controlled TvZ study with privileged training state — updated 12 August 2026**

## Executive verdict

The replay-reconnaissance phase is closed. Its useful conclusion was negative: a compact forecast
embedding of professional replay histories was not a recursively updateable decision state. This
study therefore installs and controls the retail StarCraft II simulator and tests the object that a
competitive bot would actually use:

\[
z_{t+1}=F(z_t,a_t,o_{t+1}),
\]

where (o_t) is a legal fog-of-war observation, (a_t) is the bot's own macro action, and
privileged state is available only as a training signal and to an oracle comparison controller.

The implemented system works end to end. It runs one Terran-versus-Zerg matchup on two official
maps, holds Sharpy's build execution, placement, workers, micro, defense, and combat plumbing fixed,
and exposes the same six macro actions to three controllers: current-observation MLP, recurrent GRU
belief, and exact-state oracle. The training corpus contains **48 live games and 906 randomized
30-second action intervals**, balanced over three scripted Zerg opponents and two maps.

The controlled action audit falsifies an assumption in the first design: the six named intents are
not all equally strong interventions. Economy, tech, defense, and scouting cause large, correctly
directed next-interval changes. Production is weak and pressure is only marginal. Those two actions
must be repaired before a larger policy-learning claim is credible.

On ten held-out games, the 128D recurrent belief reduces normalized hidden-state error from **0.416
to 0.338** relative to the current-observation baseline (18.8%) and future privileged-state error
from **0.384 to 0.287** (25.3%). The auxiliary teacher losses matter: removing them worsens those
errors to 0.622 and 0.576. But smaller recurrent states at 16, 32, and 64 dimensions are materially
lossier, and removing previous macro actions does not hurt. Thus the current evidence supports
useful recurrent hidden-state estimation, but not yet a minimal belief or a demonstrated dependence
on remembered own actions.

The decisive live result is negative. Across 18 paired contexts, observation and belief both score
**0.556**. The oracle scores **0.667**, but its paired advantage has a 95% interval from -0.111 to
+0.306, so this pilot does not establish a nonzero oracle gap and the fraction recovered is not
estimable. The naive point ratio is zero. Better hidden-state prediction has not yet made the bot
stronger. A six-context live ablation is more damaging to the initial formulation: removing the
privileged auxiliary losses gives the highest point score despite much worse reconstruction. The
present learning objective identifies a forecast representation, not a validated control state.

## Experimental system

### Runtime and fixed bot architecture

The runtime is retail StarCraft II `5.0.16.97563`, controlled through BurnySC2 `7.3.0`. The bot
foundation is Sharpy at pinned commit `d9577a0`; exact sources and the official Blizzard map-pack
digest are in [`data/SC2_RUNTIME_SOURCES.json`](data/SC2_RUNTIME_SOURCES.json). The tested maps are
Port Aleksander LE and Kairos Junction LE from Blizzard's Ladder 2019 Season 1 pack.

The research player is Terran. Its constant lower-level architecture is Sharpy's scripted bio
opening plus shared production execution, building placement, add-ons, supply management, worker
distribution, repairs, defensive response, gathering, attack, retreat, and cleanup. The Zerg
opponent portfolio is:

- `MacroRoach`: expanding macro into roach/ravager;
- `RoachHydra`: macro into roach/hydralisk; and
- `MutaliskBot`: an air-tech branch.

This is intentionally a controlled research platform, not a claim to have built a ladder-ready
general SC2 agent. It prevents micro and build-system engineering from changing between controller
conditions.

### Fixed macro action interface

Every 30 seconds from game time 120 seconds, the controller selects one intent:

| Action | Shared executor response |
|---|---|
| economy | prioritize workers, expansions, and gas |
| production | add barracks/reactors and marines |
| tech | add factory/starport/engineering bay, upgrades, tanks, and medivacs |
| defense | add bunkers/turrets/factory tech and tanks |
| pressure | lower the shared attack-power threshold |
| scout | spend available Orbital energy on scans of stale enemy expansion zones |

These are persistent resource-priority intents layered on the same base plan; they do not replace
micro or issue arbitrary raw unit commands.

### Legal observation and privileged training state

At each decision the current schema-3 recorder stores:

- the complete raw observation delivered to the Terran API client, and a stable 100-variable legal
  feature vector. Fourteen of the 48 randomized training games and every evaluation game use schema
  3 with the full raw protobuf projection; all 48 training games contain the same legal vector that
  the controllers actually consume;
- the previous macro action and all successful own API actions during the interval;
- exact self-state streams independently reported by both player clients, including resources,
  supply, upgrades, units, positions, health, energy, build progress, buffs, raw orders, effects,
  dead tags, action errors, and raw messages;
- opponent API actions from its own client, used only in training logs;
- a 96-variable privileged strategic vector, next legal and privileged states, opponent
  commitments, dense advantage change, terminal reward, and outcome.

The union of the two participant clients is exact for both players' hidden units, resources,
upgrades, and orders—the state relevant to this macro controller. It is not literally every private
engine-internal field, so this report calls it **API-complete strategic privileged state**, not the
entire C++ simulator memory. Map geometry and neutral resources are static or legally observed and
are not reconstruction targets.

The client streams are synchronized at the API step granularity. Across 906 training transitions,
median absolute lag is 2 game loops, the 95th percentile is 21 loops, and the maximum is 22 loops
(under one second, versus a 30-second decision interval). Lag is retained in every record.

Most importantly, observation and belief models cannot read this fusion online. The common
controller interface passes both arrays for engineering convenience, but model routing is explicit:
the observation encoder reads only (o_t), the GRU reads (o_t), its latent, and previous (a_t),
and only the oracle encoder reads privileged state.

## Controllers and learning objective

All controllers use the exact same two-layer `QHead` and six actions:

1. **Observation**: a two-layer feed-forward encoder of the current legal 100D vector.
2. **Belief**: a GRU with recursive state (z_{t+1}=F(z_t,a_t,o_{t+1})).
3. **Oracle**: the same feed-forward encoder applied to the exact 96D privileged vector.

The selected main latent size is 128. Each model is trained with offline fitted Q iteration plus a
Monte-Carlo return target on live rollouts where the macro action was assigned uniformly at random.
That randomization makes the average next-interval intention-to-treat effects identifiable within
this bot/opponent/map distribution and supplies action overlap. It does not make arbitrary
state-specific counterfactuals identifiable from 48 games.

For belief learning, auxiliary heads predict only strategically selected privileged features,
next privileged state conditional on the chosen action, six opponent commitments, and return. They
regularize the recurrent state; reconstruction is not the primary score. The model checkpoint is
selected by held-out total loss, then evaluated by actual games with no privileged input.

## Does the action interface actually control anything?

Before interpreting a learned policy, the randomized actions must induce distinct consequences.
The table reports game-cluster-bootstrap intention-to-treat differences from all other assigned
actions, in standard deviations of the named next-30-second consequence:

| Assigned action | Target consequence | Effect (SD) | Game-bootstrap 95% interval |
|---|---|---:|---:|
| economy | worker/base investment | 0.522 | [0.341, 0.684] |
| production | barracks/bio growth | 0.078 | [-0.123, 0.262] |
| tech | factory/starport/upgrades | 1.140 | [0.931, 1.361] |
| defense | static defense/tanks | 1.458 | [1.187, 1.752] |
| pressure | movement/damage proxy | 0.105 | [-0.079, 0.278] |
| scout | newly visible enemy units/structures | 1.187 | [0.990, 1.386] |

![Randomized macro-action effects](outputs/figures/macro_intervention_effects.png)

This is a useful falsification. Four controls work. `production` is mostly redundant with the
always-on bio build, and lowering the pressure threshold does not reliably change the next
30 seconds. Results involving fine choices between those actions have low treatment fidelity. The
next bot iteration should make every action mutually exclusive enough to be measurable without
discarding safe shared execution.

The scout intervention is particularly clean. On the held-out games, scout assignment produces a
mean **+14.43** visible enemy units/structures by the next decision; the five other actions range
from -3.10 to +0.62. A scan executes in 21 of 28 assigned scout intervals and never under another
assigned action.

## Held-out belief diagnostics

Ten games (194 transitions) are assigned to validation by a stable game-ID hash. They include all
three opponent scripts and both maps. The selected offline results are:

| Representation | Hidden current-state normalized MAE | Future privileged normalized MAE | Greedy agreement with oracle |
|---|---:|---:|---:|
| current observation, 128D | 0.416 | 0.384 | 0.366 |
| recurrent belief, 128D | **0.338** | **0.287** | 0.294 |
| recurrent belief, 64D | 0.440 | 0.418 | 0.314 |
| recurrent belief, 32D | 0.469 | 0.491 | 0.284 |
| recurrent belief, 16D | 0.467 | 0.518 | 0.170 |
| recurrent belief, 128D, no auxiliary losses | 0.622 | 0.576 | 0.304 |
| recurrent belief, 128D, no previous-action input | **0.326** | **0.283** | 0.320 |

Normalized MAE divides each privileged feature's error by its training standard deviation and then
averages. “Hidden” includes opponent exact state and joint distances/advantages; it excludes own
state already present in the legal observation.

Three conclusions follow.

First, recurrence plus privileged teaching learns useful hidden-state estimates. It improves both
current hidden truth and action-conditioned future state over a feed-forward observation model.
For common commitments, this is not merely stock reconstruction: roach-commitment AUROC rises from
0.727 to 0.780 and melee-commitment AUROC from 0.651 to 0.737. It does not improve every rare target;
air AUROC falls from 0.692 to 0.584 on only 2.6% positives.

![Held-out hidden-state estimation errors](outputs/figures/hidden_state_errors.png)

The belief's remaining error is not generic fog. It is concentrated in hydralisk tech (0.746
normalized MAE, slightly worse than observation), static defense (0.609), opponent gas stock
(0.604), zergling count (0.603), base count (0.555), and enemy-army proximity to the Terran main
(0.548). It most clearly improves roach-tech count (0.787 to 0.485), army-centroid distance (0.787
to 0.529), enemy-army proximity (0.712 to 0.548), and opponent structure value. Hidden tech branches,
resource intent, and attack location—not already observed own economy—are therefore the useful
teacher targets for the next filter.

Second, no tested sub-128 bottleneck preserves the same predictive quality. That is a finite-sample
operating point, not an intrinsic lower bound. The experiment supports an expressive continuous
belief, followed by compression only after control works—not an assumed small code.

Third, previous macro-action input is not currently needed: removing it slightly improves offline
teacher prediction. The legal observation already reveals much of the action's realized
consequence, the action effects persist for only one interval, and two controls are weak. This is a
negative result against claiming that the current GRU has learned the intended controlled filter.

The auxiliary-loss ablation is the opposite: removing privileged and future teachers sharply
damages hidden prediction. The recurrent Q loss alone does not reliably identify a belief from this
small offline corpus.

Greedy oracle-action agreement does **not** improve for the main belief. That is why these numbers
cannot establish decision sufficiency. A belief can estimate state better while its fitted Q head
still has action-ranking error. Only the paired tournament tests the desired claim.

## Live controller tournament

The primary tournament uses 18 identical opponent-map-seed contexts per controller: three repeats
of every combination of three opponents and two maps. Controller assignment changes only the
strategic encoder and learned policy; build execution, tactical plumbing, game limit, map,
opponent, and SC2 random seed are held fixed.

| Controller | Wins | Ties | Losses | Strict win rate | Score rate | Game-bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| current observation | 5 | 10 | 3 | 0.278 | **0.556** | [0.417, 0.694] |
| recurrent belief | 6 | 8 | 4 | 0.333 | **0.556** | [0.389, 0.722] |
| privileged oracle | 7 | 10 | 1 | 0.389 | **0.667** | [0.528, 0.806] |

![Paired live controller tournament](outputs/figures/live_controller_tournament.png)

The paired belief-minus-observation score difference is exactly 0.000, with a bootstrap interval
of [-0.222, 0.222]: belief wins five contexts, observation wins five, and eight are equal. The
oracle-minus-observation point gap is +0.111, but its paired interval is [-0.111, 0.306]. Therefore
the experiment does **not** establish the denominator required for a meaningful recovered-gap
fraction. Reporting 0% as if the oracle gap were known would overstate the evidence; the machine
readable result retains a naive point ratio of zero but marks the inferential fraction `null`.

The aggregate tie hides instability. Belief scores 0.778 on Kairos Junction versus observation's
0.556, but 0.333 on Port Aleksander versus 0.556. It also helps most against MutaliskBot (0.833
versus 0.583) while hurting against MacroRoach (0.333 versus 0.500). Each stratum contains only six
games, so these are failure-localization clues, not subgroup discoveries.

Action choice supplies a concrete explanation. The belief chooses economy or defense on 250 of
345 decisions (72.5%) and chooses tech or pressure only 16 times (4.6%). The oracle's corresponding
rates are 37.8% and 27.4%. Thus the belief's more accurate hidden estimates feed a poorly calibrated,
collapsed action ranking. This is consistent with its worse greedy oracle agreement offline and
shows why state-reconstruction lift cannot stand in for decision sufficiency.

### Live representation ablation

The same four belief variants were then run on six new paired contexts, one of every opponent-map
combination. These small results are deliberately reported as a sensitivity test, not a tournament
ranking:

| Belief variant | Wins-ties-losses | Score rate | Bootstrap 95% interval |
|---|---:|---:|---:|
| 128D, main | 2-2-2 | 0.500 | [0.167, 0.833] |
| 64D | 3-2-1 | 0.667 | [0.333, 0.917] |
| 128D, no privileged/future auxiliary losses | 3-3-0 | **0.750** | [0.583, 0.917] |
| 128D, no previous-action input | 3-2-1 | 0.667 | [0.333, 0.917] |

No interval supports a confident ordering with six games. Nevertheless, the direction falsifies a
tempting inference: the auxiliary losses that reduce hidden current-state MAE from 0.622 to 0.338
do not show a control benefit here; their main model trails the no-auxiliary model by 0.250 score
points, with paired interval [-0.083, 0.500] for no-auxiliary minus main. Likewise, remembering the
previous macro action has no demonstrated benefit. The current teachers encourage predictively
useful detail, but the small fitted-Q learner does not convert it into robust action values.

## Active scouting and uncertainty

Under the learned belief's offline greedy policy, scout is selected on 39 of 194 held-out
transitions. Mean six-commitment entropy is 0.767 bits when scout is selected versus 0.740 otherwise.
That small association is directionally sensible but not causal and not enough to claim learned
value of information. The live scouting-disabled A/B result below is the relevant control.

The A/B assigns 12 fresh opponent-map-seed contexts to the same frozen 128D belief policy with scan
execution available or disabled. In both arms the policy may choose the `scout` intent; only the
executor's ability to issue a scan changes. Once a scan changes the next legal observation, later
beliefs and actions are properly allowed to diverge.

| Scout executor | Wins | Ties | Losses | Score rate | Bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|
| scan available | 3 | 7 | 2 | **0.542** | [0.375, 0.708] |
| scan disabled | 2 | 7 | 3 | **0.458** | [0.292, 0.625] |

The paired scan-on minus scan-off effect is +0.083 with interval **[-0.125, 0.333]**. Scan-on is
better in three contexts, equal in seven, and worse in two. The manipulation has high fidelity:
15 scans execute in the enabled arm and zero in the disabled arm. Following a selected scout
intent, the mean legally visible enemy-unit/structure count is 28.66 with scans versus 14.44 without.

The policy also selects scout at higher predicted commitment entropy: 0.753 versus 0.729 bits for
other enabled-arm decisions. Thus the experiment establishes all links except the last one: the
belief exposes uncertainty, the policy sometimes requests information, scans reveal hidden units,
and the changed observations alter outcomes. It does **not** establish positive expected playing
value at this sample size. Active scouting is promising, not yet useful in the statistically
defensible sense.

## Relation to the replay reconnaissance

The previous report used omniscient professional replays to ask whether histories could be merged
without losing action-conditioned predictions. Its eight-dimensional target-relative forecast code
failed as a state. A richer 64D decision signature retained most regularized full-history predictive
lift but was not recursively closed: its learned update had much lower fidelity than re-encoding
full history, and small discrete/hybrid codes had high distortion.

That work remains background evidence for two choices here: do not impose a finite strategy
vocabulary, and require recursive control performance rather than attractive geometry. It is not
evidence that a legal-observation bot possesses a belief. The current live system directly supplies
the missing controlled dynamics and legal observation stream.

## Position against prior work

SC2LE established StarCraft II as a large, partially observed, long-horizon multi-agent control
problem and exposed the game API ([Vinyals et al., 2017](https://arxiv.org/abs/1708.04782)).
AlphaStar demonstrated full-game strength with recurrent policies and human replays, but did not
publish the observation-versus-privileged gap experiment implemented here
([Vinyals et al., 2019](https://www.nature.com/articles/s41586-019-1724-z)). Full-game modular bots
such as TStarBots show why a fixed macro interface and scripted mechanics are practical
([Sun et al., 2018](https://arxiv.org/abs/1809.07193)).

Methodologically, this project is closest to belief-representation learning that uses state only
during training and keeps reward-relevant state features
([Wang et al., 2023](https://proceedings.mlr.press/v202/wang23p.html)), and to asymmetric Q-learning
with privileged offline state
([Baisero, Daley, and Amato, 2022](https://proceedings.mlr.press/v180/baisero22a.html)). Predictive
state representations motivate action-conditioned recursive updates rather than a static forecast
([Littman and Sutton, 2001](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)).
DeepMDP formalizes a stronger abstraction test: preserve reward and action-conditioned next-latent
distributions so value error is bounded, rather than reconstructing every state coordinate
([Gelada et al., 2019](https://proceedings.mlr.press/v97/gelada19a.html)). The value-equivalence
principle goes further: limited model capacity should preserve Bellman updates for the policy and
function class actually used for control
([Grimm et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html)).
Those are now better descriptions of the desired SC2 history equivalence than privileged-feature
reconstruction. The no-auxiliary ablation is direct empirical motivation for that change.
The 2026 StarWM preprint predicts structured future SC2 observations and reports built-in-AI gains,
but its primary world model predicts observations rather than measuring recovery of a privileged
controller gap ([Zhang et al., 2026](https://arxiv.org/abs/2602.14857)).

The scientifically useful question here is narrower and falsifiable: under identical mechanics and
actions, does a recursively learned legal-observation belief recover the performance that exact
hidden state makes possible?

## Limitations

- This is one matchup, two older official maps, and three scripted opponents. It is a controlled
  first experiment, not ladder generalization.
- The privileged fusion is API-complete for strategically relevant player state, not every private
  simulator variable.
- Forty-eight randomized training games provide excellent action overlap but limited conditional
  coverage. Fitted Q values can extrapolate even when marginal treatments are randomized.
- Two of six actions are weak interventions. Their labels overstate how much control they exert.
- A 720-second limit converts unresolved games to ties. Tournament results therefore report both
  strict win rate and score rate with ties worth 0.5.
- Auxiliary prediction quality and oracle-action agreement are diagnostics, not the objective.
- The replay results remain observational. The live action effects and controller assignments are
  controlled within this simulator distribution, but do not identify effects against arbitrary
  opponents or policies.

## What to implement next

The thesis should now study **decision-aware privileged belief learning**: learn a recursive legal-
observation memory whose distortion is disagreement in supported action advantages, rewards, and
next-belief distributions—not average error over a hand-selected privileged vector. The bot should
use the same object as an opponent belief and active-sensing state. This is scientifically useful
because it tests when a state teacher available only in simulation can improve control under partial
observability without asking the latent to reproduce irrelevant truth.

The next bot iteration should:

1. repair the macro interface so `production` and `pressure` cause clean, mutually distinguishable
   resource and movement commitments, and add explicit anti-roach versus anti-air commitments so
   hidden opponent state can change the best action;
2. first demonstrate a reproducible oracle advantage on at least 100 paired contexts. Without a
   positive privileged-control gap there is nothing for a belief to recover. The observed paired
   score-difference standard deviation is 0.49, so a normal-approximation half-width of 0.10 alone
   requires about 91 contexts;
3. collect randomized conditional action rollouts around states where the oracle's action margins
   differ, including explicit scan/no-scan randomization at matched belief uncertainty;
4. train the recurrent belief against oracle action-advantage/Bellman targets and reward plus
   action-conditioned next-latent distributions, using conservative offline policy improvement;
5. repeat the paired observation/belief/oracle tournament, preregister the score tolerance, and only
   then compress or quantize the belief under actual tournament regret.

The most direct strength experiment is therefore a **100-context paired observation/belief/oracle
tournament on the repaired counter-build action interface**, with an embedded random scan gate only
where oracle information changes the optimal macro action. The primary endpoint is belief minus
observation score; the secondary endpoint is the fraction of a statistically established oracle
gap recovered. That can directly demonstrate increased playing strength and value of information,
rather than rewarding hidden-state reconstruction.

## Reproducibility

Setup is documented in [`docs/LIVE_SC2_SETUP.md`](docs/LIVE_SC2_SETUP.md). The main implementation is
in [`src/sc2_strategy/belief/`](src/sc2_strategy/belief/); rollout, training, tournament, diagnostic,
and plotting entry points are in `scripts/`. Downloaded games, maps, model checkpoints, raw JSON,
logs, and replays remain ignored because they are large or redistributable assets. Selected result
tables and figures are committed under `outputs/tables/live_belief/` and `outputs/figures/`.

## Hard conclusion

The implemented equivalence relation that the evidence supports is narrow: two legal SC2 histories
may be merged for **forecasting the selected opponent summaries under the randomized behavior
policy** when the recurrent encoder gives the same commitment, hidden-feature, and next-state
predictions. The evidence does **not** support merging them for decision-making. A decision-valid
relation must additionally preserve immediate reward and the distribution of next belief/value for
every adequately supported macro action—or, more minimally, the same action advantages/Bellman
updates. The current 128D belief fails that test in play.

The resulting object is an expressive **continuous, finitely approximable predictive memory**, not
a demonstrated discrete, hybrid, or sufficient strategic state. It is mechanically recursively
updateable from `(z, previous action, next legal observation)`, but its control sufficiency is
falsified by the zero belief-versus-observation score lift and by the no-auxiliary model outperforming
the better reconstructor in the small live ablation. Previous-action input has no demonstrated value
under this coarse 30-second interface; that is the only historical information the present evidence
provisionally permits the bot to forget. It cannot yet safely forget any hidden tech, economy, or
army-location variable for competitive play, and it need not reconstruct unit tags or other details
unless they change supported action values.

**Hard recommendation:** make the thesis and bot model a decision-aware recurrent belief distilled
from privileged **action advantages and controlled latent transitions**, after repairing the action
interface and establishing an oracle gap. Do not optimize privileged reconstruction, invent a
strategy vocabulary, or compress the latent yet. The current system has proved that a belief can
predict hidden state better; it has also proved that this alone does not make the bot stronger.
