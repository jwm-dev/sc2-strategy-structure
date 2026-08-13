# An information-sensitive strategic belief benchmark in live StarCraft II

**Updated 2026-08-12.** This report supersedes the earlier weak macro-policy benchmark. The replay
work remains useful background, but the primary evidence here comes from controlled, full games in
the retail StarCraft II simulator.

## Executive conclusion

The replacement benchmark finally makes hidden information exploitable through the action
interface.

Across the same six balanced, held-out TvZ contexts:

| controller | wins-ties-losses | win rate | score rate | paired difference from observation |
|---|---:|---:|---:|---:|
| current legal observation | 3-0-3 | 50.0% | 50.0% | - |
| recurrent legal-history belief | 6-0-0 | 100.0% | 100.0% | +50.0 pp, 95% paired bootstrap [16.7, 83.3] |
| privileged-state expert | 6-0-0 | 100.0% | 100.0% | +50.0 pp, 95% paired bootstrap [16.7, 83.3] |
| recurrent belief, scouting disabled | 3-1-2 | 50.0% | 58.3% | +8.3 pp, 95% paired bootstrap [-41.7, 58.3] |

On these contexts the belief recovered **100% of the observed oracle score gap**. Disabling its one
information-gathering action reduced score by 41.7 points; the paired interval is [8.3, 75.0]. The
cleanest mechanism is the hidden mutalisk branch: the current-observation expert selected the
anti-armor doctrine and lost both games, while the oracle and recurrent belief selected anti-air
and won both.

This is a mechanism demonstration, not yet a population estimate. There are only six held-out
contexts, all on one map, and outcome separation is concentrated in the mutalisk branch. One
roach-context outcome differs even though both deterministic experts chose anti-armor, exposing
residual mechanics variance. The correct conclusion is therefore narrow but hard: **legal history
plus active scouting can change a strategic commitment and win games in this interface; more belief
architecture tuning is now meaningful, but only after the payoff matrix is made uniformly
information-sensitive and the effect is replicated at larger scale.**

![Paired benchmark result](outputs/figures/hidden_commitment_benchmark.png)

## The controlled benchmark

### Fixed simulator and bot shell

The system runs StarCraft II 5.0.16 through BurnySC2 and Sharpy. It fixes matchup, map, economy,
build execution, placement, worker management, combat movement, defense, and tactical plumbing.
Only the strategic controller changes. Games may run for 1,500 game seconds instead of the old
720-second truncation; every final evaluation resolved except one no-scout ablation tie.

The initial benchmark is Terran versus Zerg on Port Aleksander LE. At every strategic decision the
recorder saves:

- the complete legal raw observation delivered to the Terran client and a stable feature vector;
- the bot's previous macro action and all API actions executed between decisions;
- both clients' exact own-state streams, fused into a privileged training vector;
- opponent actions visible to the instrumentation, next observations and states, rewards, and the
  terminal outcome; and
- every intervening legal observation, not just decision snapshots, so a recurrent controller can
  preserve transient scouting evidence.

The privileged fusion is training/evaluation instrumentation. The observation expert's action path
never computes a privileged branch. The recurrent controller's online `select` method deliberately
ignores the privileged argument and updates only as

`z[t+1] = F(z[t], own_action[t], legal_observation[t+1])`.

### Shared opening, hidden commitment

The opponent draws one of three seeded commitments. `--branch auto` samples it from the seed; the
evaluation runner uses a concealed, balanced cycle so every controller sees the same two contexts
per branch.

All branches share four bases, six gases, drone count, pool/lair timing, queens, an eight-ling
screen, and—critically—roach warren, spire, and baneling nest. Thus a legal sighting or persistent
snapshot of a tech structure does not disclose the commitment. At 200 seconds only unit production
diverges:

| hidden branch | committed force | privileged counter |
|---|---|---|
| roach/ravager | 34 roaches, up to 8 ravagers | anti-armor |
| mutalisk | 24 mutalisks | anti-air |
| ling flood | 120 speedlings with melee/armor upgrades | anti-swarm |

Branch production ends at 600 seconds. The army is held until a timed all-in at 660 seconds. Generic
cleanup tactics are gated until that attack, preventing branch units from leaking across the map
early.

### Strong, irreversible actions

Every controller uses the same four-action interface. A doctrine locks once selected:

- **anti-armor:** marauders, concussive shells, and bunkers;
- **anti-air:** thors, vikings, and missile turrets;
- **anti-swarm:** hellbats, hellions, widow mines, and bunkers; and
- **scout:** two legal orbital scanner sweeps over the opponent main and natural, spending energy
  while leaving the doctrine unlocked.

The first decision is at 420 seconds and subsequent decisions are 60 seconds apart. The delay is
intentional: a scan is transient, so the next snapshot alone need not contain what the scan exposed.
A legal-history controller can remember it.

### Three matched controllers

1. **Observation expert.** A deterministic current-observation detector chooses a counter only from
   currently visible or legally remembered enemy units. If still uncertain, it scans once and then
   falls back to anti-armor.
2. **Belief controller.** A single 64-unit GRU recursively consumes every legal observation and its
   previous actions. It scans once, then selects the doctrine with the largest predicted privileged
   action advantage.
3. **Oracle expert.** The same deterministic mapping reads exact opponent units in privileged state
   and chooses the corresponding doctrine.

The oracle is not a learned upper bound and has no hidden-state reconstruction objective. It is a
deterministic test of whether the action interface can convert hidden truth into better outcomes.

## Validity gates and negative results

Several earlier versions failed for informative reasons and were rejected before the final run:

- **Weak actions:** the original six generic macro intents often led to the same build and outcomes,
  so an oracle gap could not be expected.
- **Tech-structure leakage:** branch-specific structures persisted as legal fog-of-war snapshots.
  A static policy could therefore appear to have memory. The final opponent constructs all three.
- **A nominal scout that did not scan:** Sharpy's generic scanner did not reliably issue the desired
  API action. The benchmark now records two actual scanner-sweep commands for each scout action.
- **Scan leakage at short intervals:** frequent decisions still contained the transient reveal. The
  interval was extended to 60 seconds and scouting limited to one action.
- **Premature attack leakage:** a generic finish-enemy tactic sent units before the timed all-in. It
  is now gated at 660 seconds.
- **Outcome truncation:** 720 and then 1,000 seconds produced ties after successful defenses. Final
  games allow 1,500 seconds.
- **Baneling execution instability:** helper tactics cancelled baneling morphs. The third branch is
  honestly named ling flood rather than claiming a baneling composition that was not produced.

These failures are why reconstruction and offline classification were not accepted as evidence.
The gate was a paired oracle win-rate advantage in completed games.

## Training

The belief was trained once, without an architecture sweep, from 18 short observation-expert
trajectories (six per branch, seeds 43000-43017). Fifteen games form the training set and one game
per branch forms a deterministic validation set. These games end at 540 seconds because they are
only for the two-decision scan/history signal; held-out control evaluation uses separate seeds and
full games.

The primary target is the privileged expert's counter-action advantage vector. Cross-entropy on the
correct counter and advantage regression dominate the loss. A branch-classification head has weight
0.10 and is diagnostic only. The model does not reconstruct the board. It obtained 100% counter
accuracy on the 15 training and three validation trajectories, but those tiny offline numbers are
not the result of interest.

No full-game held-out outcome was used to select the architecture. The checkpoint, scaler, metadata,
training script, fixed seed, and held-out result tables are committed.

## Full-game results

### Privileged gap first

The oracle and observation experts were evaluated before the belief controller on seeds
42000-42005, balanced as roach, mutalisk, ling, roach, mutalisk, ling. The oracle won 6/6. The
observation expert won 3/6. Pairing by seed/branch gives an oracle-minus-observation score difference
of +0.500 with a 20,000-resample percentile interval [0.167, 0.833].

This establishes the required empirical performance gap for these contexts. The branch audit is
more informative than the aggregate:

| branch | observation | belief | oracle | observation doctrine | belief doctrine |
|---|---:|---:|---:|---|---|
| roach/ravager | 1/2 | 2/2 | 2/2 | anti-armor, anti-armor | anti-armor, anti-air |
| mutalisk | 0/2 | 2/2 | 2/2 | anti-armor, anti-armor | anti-air, anti-air |
| ling flood | 2/2 | 2/2 | 2/2 | anti-swarm, anti-swarm | anti-swarm, anti-swarm |

The mutalisk cell is the clean causal-by-design contrast: matched hidden branch, controller
assignment, fixed shell, different information-dependent doctrine, and different outcome in both
contexts. The ling branch is already legally visible enough for the current policy. The roach cell
contains one outcome difference with identical expert doctrine and therefore cannot be attributed
to hidden information.

### Gap recovery

The frozen recurrent checkpoint then played the same six held-out contexts and won all six. Its
paired score lift over observation is +0.500 [0.167, 0.833], and its difference from oracle is zero
in all six contexts. Point-estimate oracle-gap recovery is therefore

`(belief score - observation score) / (oracle score - observation score) = 1.0`.

This does **not** mean the belief reconstructed the hidden state perfectly. It chose the correct
oracle doctrine in five of six games; one roach game was misclassified as anti-air and still won.
That is useful evidence for an action-relevant belief: perfect truth recovery is neither observed
nor required for the measured decision outcome.

### Active scouting

The same checkpoint was evaluated with `max_scouts=0`. It chose anti-swarm in all six contexts and
scored 3-1-2 (58.3%). Re-enabling the one scout action improved paired score by +0.417 [0.083,
0.750], with three improved and three unchanged contexts. The raw action logs verify zero scanner
sweeps in the ablation and two actual sweeps per scouting decision otherwise.

This is evidence that the recurrent controller uses legally acquired information, rather than only
a branch prior. It is not yet a general result about optimal scouting: the scout timing is fixed,
the scan cost is not independently randomized, and the six paired contexts are small.

## What the result does and does not show

Supported:

- privileged hidden composition has control value under the revised irreversible doctrines;
- a recursive legal-history representation can preserve a transient scouting reveal that a
  current-observation expert fails to exploit;
- privileged action-advantage distillation can recover the observed oracle gap without reconstructing
  irrelevant board details; and
- explicit information gathering contributes materially in these contexts.

Not supported:

- that a 64-unit GRU is the best or smallest belief representation;
- that branch classification is a sufficient objective;
- that the three scripted branches span SC2 strategy;
- that the 100% gap-recovery estimate will persist across maps, opponent variants, or a larger
  sample; or
- that all three payoff-matrix rows are information-sensitive. Only the mutalisk row is currently
  clean; ling is visible to the static expert and one roach result contains mechanics noise.

The benchmark makes a controller comparison causal by controlled assignment, but it does not turn
observational replay labels into causal counterfactuals. The older replay analyses should remain
background priors and sanity checks.

## Relation to prior work

SC2LE defined the environment and API ([Vinyals et al.,
2017](https://arxiv.org/abs/1708.04782)); AlphaStar demonstrated full-game play with privileged
training machinery but did not publish this paired legal-observation/oracle gap experiment
([Vinyals et al., 2019](https://www.nature.com/articles/s41586-019-1724-z)). The use of privileged
state only during learning is closest to asymmetric actor-critic methods ([Pinto et al.,
2017](https://arxiv.org/abs/1710.06542)) and asymmetric Q-learning ([Baisero, Daley, and Amato,
2022](https://proceedings.mlr.press/v180/baisero22a.html)).

The recurrent object is a practical predictive/belief state, not a replay cluster; compare
predictive state representations ([Littman and Sutton,
2001](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)),
bisimulation metrics ([Ferns, Panangaden, and Precup,
2004](https://dl.acm.org/doi/10.5555/1036843.1036883)), deep bisimulation for control ([Gelada et
al., 2019](https://proceedings.mlr.press/v97/gelada19a.html)), and value-equivalent models ([Grimm et
al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html)).
The experimental lesson is consistent with that literature: preserve distinctions that change
supported action values, not every latent pixel, unit, or hand-named strategy.

## Reproducibility

The retail client and official map assets cannot be redistributed. Setup instructions and pinned
tool revisions are in `docs/LIVE_SC2_SETUP.md` and `data/SC2_RUNTIME_SOURCES.json`.

Key artifacts:

- `src/sc2_strategy/hidden_commitment/`: opponent, actions, controllers, recurrent model, and schema;
- `scripts/run_hidden_commitment_game.py`: one full game;
- `scripts/run_hidden_commitment_tournament.py`: balanced, restartable, paired runs with a hard
  two-worker cap;
- `scripts/train_hidden_commitment_belief.py`: fixed one-model training run;
- `scripts/summarize_hidden_commitment.py`: outcomes, paired bootstrap, gap recovery, and figure;
- `outputs/models/hidden_commitment_belief_v2.pt`: frozen checkpoint and scaler;
- `outputs/tables/hidden_commitment/`: training diagnostic and full-game result tables; and
- `outputs/figures/hidden_commitment_benchmark.png`: primary result.

Large raw JSON trajectories are ignored by Git because each stores complete legal API observations.
All evaluation contexts, phases, seeds, and commands are specified in the setup guide and the
committed result CSV.

## What to implement next

Do **not** run a belief architecture sweep next. First strengthen the experimental object:

1. make all three doctrine-by-branch rows exhibit replicated correct-counter advantages using fixed
   controllers, without using branch labels online;
2. run at least 60 balanced paired contexts across two maps and several harmless opening/staging
   variants, with observation/oracle gates completed before belief evaluation;
3. randomize scout availability or timing within matched belief pairs, while accounting explicitly
   for energy and delayed production cost;
4. report action agreement with the oracle, score, win rate, and gap recovery by branch—not only
   aggregate reconstruction or classification; and
5. only after the control effect replicates, compare recurrent capacity, history truncation, and
   privileged auxiliary losses to find the smallest decision-sufficient belief.

The most direct playing-strength experiment is a preregistered 60-context
observation/belief/oracle/scout-ablation tournament on a uniformly validated payoff matrix. The
primary endpoint should be paired belief-minus-observation score; secondary endpoints should be
oracle-gap recovery and belief-minus-no-scout score.

## Hard conclusion

The useful equivalence relation is not “same build cluster” or “same reconstructed hidden board.”
For this benchmark it is: **two legal histories are equivalent when, after the same available
scouting and doctrine actions, they induce the same ordering of continuation values to the required
tolerance.** A recursively updated continuous belief is one workable finite approximation; the
experiment does not establish that it is minimal or ontologically continuous.

The bot can safely forget hidden details that do not change the anti-armor/anti-air/anti-swarm/scout
value ordering. It cannot safely forget transient evidence of the opponent's committed army: doing
so loses the mutalisk response and, in this sample, 41.7 score points relative to the same recurrent
controller with scouting.

**The thesis should model an action-value-sufficient recursive belief from legal observations and
own scouting history. The bot should next be tested in the larger uniformly action-sensitive paired
tournament above. That experiment—not better hidden-state reconstruction—would most directly show
that the learned belief increases playing strength.**
