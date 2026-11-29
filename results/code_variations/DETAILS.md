# Code variations: details

Methods, every statistic, sources and caveats behind the [short page](README.md). All tables are in [RESULTS.md](RESULTS.md).

The comparisons, the outcome and the training lengths were fixed in [PLAN.md](PLAN.md) before the cloud runs started (commit `799d9932`). The trainable look-ahead in the LSTM agent was added to the plan about an hour after the launch, before any result was looked at (commit `9fd6682e`). The free look-ahead per cell is not in the plan and is exploratory. Six local pilot runs in the door room (one seed, stopped at 20 M frames) and 18 short test runs came before the plan and are not counted.

The trainable spacing and orientation of 28 November was added to the plan before its launch (commit `6003dcba`). Three of its reading rules were added about an hour after the launch, before any score, or any spread beyond the first few minutes of training, had been looked at (commit `578d578a`): the limit of 1.2 for the ratio to the control together with the factor of 1.3 on the control's variance, module means read by their sign, and the limit of 2 % for cells at ± 50 %. The same commit widened the expected interval of a score difference to about ± 8 points. Two trial runs of 6 M frames came before that part of the plan, and two test runs of 8 M frames at the launch checked that a stopped machine resumes. None is counted.

**Runs added after a first look (not in the plan).** Early looks at 200 and 250 M frames showed the codes with spread far ahead and still rising. Three blocks were added for that reason: the ten codes of the 300 M block continued to 600 M, and two codes (spread × 3, and Ouchi & Fujisawa with spread, shear and moved fields) in the door room and in the LSTM agents. They were started only after the planned 300 M readout had confirmed the effect. The rule, written down before that readout, was that spread × 3 must score above the grid-only code with p < 0.05. Everything these runs show is descriptive. The planned 300 M readout is not affected: it uses the scores and tests recorded before the runs were continued.

## What was run

| block | room | agent | codes | agents per code | frames |
|---|---|---|---|---|---|
| open room, core | open | code only | 8 | 8 | 600 M |
| open room, screen | open | code only | 10 | 8 | 300 M |
| door room | wall with a door + obstacle | code only | 6, plus no code with 3 agents for 300 M | 8 | 600 M |
| trainable look-ahead | open and door | code only | 2 starts, plus 4 control runs | 4 | 600 M |
| free look-ahead per cell | open and door | code only | 1, plus 2 control runs | 2 | 300 M |
| LSTM agents | mix of 21 changed rooms | LSTM + first-person vision | 4 | 8 | 500 M |
| trainable look-ahead, LSTM agents | mix of 21 changed rooms | LSTM + first-person vision | 2 starts, plus 2 control runs | 4 | 500 M |
| added: open room, screen continued | open | code only | the same 10 | 8 | 300 M → 600 M |
| added: door room | wall with a door + obstacle | code only | 2 | 8 | 600 M |
| added: LSTM agents | mix of 21 changed rooms | LSTM + first-person vision | 2 | 8 | 500 M |
| added on 28 November: trainable spacing and orientation | open | code only | 2 step sizes, each with a control | 8 | 600 M |

257 planned training runs, the 6 exploratory free look-ahead runs and 64 added ones (32 after a first look, and the 32 of 28 November). The continued runs are the same 80 runs trained further from the state saved at 300 M frames (network, optimizer and random-number state). Their episodes start afresh at that point, as they do whenever a spot machine is stopped and a run resumes. All but the six "free look-ahead" runs ran on spot L4 GPUs in the cloud.

**The agent.** The code-only agent is the one of the main study in which predictive cells first showed a benefit: a feed-forward policy (two layers of 256 units) whose image shows only its heading. It has no memory and cannot see walls, so the code is its only source of position. Its inputs are the image, the code at the current place, the code remembered from the last time the goal was reached, the last action and the last reward. Training is unchanged from the main study (A2C, 32 parallel rooms, learning rate 3e-4).

**The rooms.** The open room is the 2.5 m room of the main study. The door room is layout DO1 of the room-change study: a wall across the room at x = −0.4 m with one 0.6 m doorway, and a 0.5 m obstacle. It is the same for every agent and every episode. Because the agent cannot see, it has to learn where the wall, the door and the obstacle are from the code.

**The task** is unchanged: 90 s episodes, one hidden goal per episode, 10 points per arrival, and a new random start place after every arrival. The LSTM agents train in a mix of 21 rooms, one per episode: ten layouts with a door wall, an obstacle or both, each with and without a goal that moves once in mid-episode, and the open room with a moving goal.

## The codes

Every four-module code is the 512-cell population of its seed with one thing changed. Only `mecreal` changes several things at once. These codes share the phase draws and the module orientations. The codes with predictive cells share the same 169 predictive cells (43 / 42 / 42 / 42 per module), except `p100`, where all 512 cells are predictive. The one-module codes `m1` and `m1var` are a separate population with its own phases. Module spacings are 40.0 / 56.8 / 80.7 / 114.5 cm.

| name | what changes | exact setting | source |
|---|---|---|---|
| `gc100` | nothing: grid cells only | | |
| `u20` | 169 predictive cells look 20 cm ahead | | code of the main study |
| `prop10` | look-ahead = 10 % of module spacing | 4.0 / 5.7 / 8.1 / 11.5 cm | follow-up 1 |
| `prop27` | look-ahead = 27 % of module spacing | 10.8 / 15.3 / 21.8 / 30.9 cm | mean of Ouchi & Fujisawa |
| `mec` | per cell, a fraction of module spacing | normal, mean 0.27, SD 0.11, kept between 0.01 and 0.5 | Ouchi & Fujisawa 2024, Fig. 3G |
| `gard` | per cell, one of the 108 recorded look-aheads in cm | mean 8.3 cm, median 6 cm, the same list in every module | lab analysis of the Gardner et al. 2022 recordings |
| `rand` | per cell, uniform between 0 and 40 cm | mean 20 cm | follow-up 6 |
| `two` | half of each module's predictive cells 10 cm, half 30 cm | mean 20 cm | follow-up 6 |
| `side` | 20 cm to the left of the direction of travel | | follow-up 6 |
| `lr30` | 20 cm, 30° left of ahead for half the predictive cells, 30° right for the others | | loosely after theta sweeps (Vollan et al. 2025). They report about 20° for grid modules and up to about 30° with the most cells. There the whole module alternates from one theta cycle to the next. Here half the cells always look left and half always right. |
| `p100` | all 512 cells look 20 cm ahead | | reference |
| `gcvar` | grid only, per-cell spacing and orientation spread | spacing SD 6 % of module spacing, orientation SD 1° | Redman et al. 2025, their model of module R12 |
| `gcvar3` | the same, three times larger | 18 %, 3° | beyond the recorded range |
| `gcshear` | grid only, each module's lattice sheared along a wall | shear 0.13, ellipticity 1.14 | Stensola et al. 2015 |
| `gcjit` | grid only, every firing field moved a little | about 6 % of the spacing, 2.4 to 6.9 cm | our own choice, see below |
| `mecreal` | `mec` with the `gcvar` spread, shear and moved fields together | | |
| `m1`, `m1var` | grid only, one module of 512 cells at 81 cm, without and with the `gcvar` spread | | Redman et al. 2025 |
| `none` | no code | | floor |

How each change is built (`code/codes_var.py`):

- **Look-ahead.** A predictive cell fires for the place a fixed distance ahead of the agent along its direction of travel. The remembered goal code uses the same look-aheads.
- **Spread within a module.** Each cell draws its own spacing and orientation from a normal distribution around its module's values.
- **Shear.** The lattice of a module is sheared along one of the two wall directions (chosen at random per module). A shear of 0.13 turns the lattice axes by up to 7.4°, depending on how the lattice lies to the wall. It makes the pattern elliptical (long axis / short axis 1.14).
- **Moved fields (jitter).** Each cell's map is warped by a smooth random displacement field, different for every cell, with a wavelength of 1.5 to 2.5 grid spacings. The root-mean-square move of a field is 6 % of the spacing. The mean move is 5.4 %.
- **Trainable look-ahead.** One forward distance per module, shared by the predictive cells of that module. It is trained by the same loss as the policy, with its own learning rate (1e-4). In the free version each of the 512 cells of the grid-only code has its own forward and sideways distance, starting at zero. In a control run every look-ahead gradient gets a random sign at each update, so the look-aheads move by noise alone.
- Each change draws from its own random stream. Turning one on never alters another, and with all of them off the population is bit-identical to the one of the main study (checked on the cells and on short deterministic training runs).
- `code/codes.py`, the population of the main study, is not changed. Earlier studies in this repository record its exact text by checksum. The variations are in `code/codes_var.py`. The cloud runs were made with the same code when it still sat in `code/codes.py` (commits `799d9932` to `9fd6682e`).

## Outcome and tests

As fixed in the plan. The outcome is the training score: the mean reward per episode over the last 25 M frames before the mark (about 4,600 episodes per agent). For the LSTM agents it is the last 50 M frames (about 9,300 episodes). The 200-episode test of the final network is reported beside it in RESULTS.md. In the runs of October the test was the noisier of the two (SD of a paired difference 4.7 against 3.1 points), because a network's score moves from checkpoint to checkpoint.

Comparisons are paired within seed. Named comparisons use a paired t-test with Holm correction inside their list. The exact sign-flip p is given uncorrected. Everything else is descriptive and shown with a 95 % confidence interval.

## Results

In every table a positive difference means that the first code scores higher. "Agents higher" counts the agents for which it does. Scores are points per 90 s episode, ± the standard error over agents.

### Open room after 600 M frames (follow-ups 1, 3 and 6)

The four named comparisons, Holm-corrected together:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| 10 % of spacing − 20 cm ahead | −5.3 ± 2.2 | −10.4 to −0.2 | 0.043 | 0.11 | 0.070 | 2 of 8 |
| Ouchi & Fujisawa (mean 27 %) − 20 cm ahead | +0.6 ± 2.0 | −4.0 to +5.3 | 0.76 | 0.76 | 0.65 | 4 of 8 |
| lab recordings (median 6 cm) − 20 cm ahead | −7.1 ± 1.7 | −11.2 to −2.9 | 0.005 | 0.020 | 0.016 | 1 of 8 |
| 20 cm sideways − 20 cm ahead | −5.1 ± 2.0 | −9.7 to −0.4 | 0.036 | 0.11 | 0.047 | 2 of 8 |

All eight codes against the 20 cm code:

| code | agents | training score ± SEM | difference to 20 cm ahead ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 34.9 ± 5.2 | −8.4 ± 1.9 | −13.0 to −3.8 | 0.003 | – | 0 of 8 |
| 20 cm ahead (`u20`) | 8 | 43.3 ± 5.2 | – | – | – | – | – |
| 10 % of spacing (`prop10`) | 8 | 38.0 ± 5.4 | −5.3 ± 2.2 | −10.4 to −0.2 | 0.043 | 0.11 | 2 of 8 |
| 27 % of spacing (`prop27`) | 8 | 43.9 ± 3.6 | +0.6 ± 2.1 | −4.5 to +5.6 | 0.80 | – | 5 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 43.9 ± 4.3 | +0.6 ± 2.0 | −4.0 to +5.3 | 0.76 | 0.76 | 4 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 36.2 ± 4.4 | −7.1 ± 1.7 | −11.2 to −2.9 | 0.005 | 0.020 | 1 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 44.0 ± 4.6 | +0.7 ± 1.6 | −3.1 to +4.6 | 0.67 | – | 5 of 8 |
| 20 cm sideways (`side`) | 8 | 38.2 ± 3.8 | −5.1 ± 2.0 | −9.7 to −0.4 | 0.036 | 0.11 | 2 of 8 |

The same against the grid-only code:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 34.9 ± 5.2 | – | – | – | – | – |
| 20 cm ahead (`u20`) | 8 | 43.3 ± 5.2 | +8.4 ± 1.9 | +3.8 to +13.0 | 0.003 | – | 8 of 8 |
| 10 % of spacing (`prop10`) | 8 | 38.0 ± 5.4 | +3.1 ± 1.6 | −0.8 to +6.9 | 0.10 | – | 6 of 8 |
| 27 % of spacing (`prop27`) | 8 | 43.9 ± 3.6 | +9.0 ± 2.7 | +2.6 to +15.4 | 0.013 | – | 7 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 43.9 ± 4.3 | +9.0 ± 2.6 | +3.0 to +15.1 | 0.010 | – | 7 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 36.2 ± 4.4 | +1.3 ± 1.5 | −2.3 to +4.9 | 0.41 | – | 4 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 44.0 ± 4.6 | +9.1 ± 1.9 | +4.6 to +13.7 | 0.002 | – | 8 of 8 |
| 20 cm sideways (`side`) | 8 | 38.2 ± 3.8 | +3.3 ± 2.5 | −2.7 to +9.3 | 0.23 | – | 5 of 8 |

Further comparisons, descriptive and not corrected:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| 27 % of spacing − 20 cm ahead | +0.6 ± 2.1 | −4.5 to +5.6 | 0.80 | – | 0.80 | 5 of 8 |
| random 0 to 40 cm − 20 cm ahead | +0.7 ± 1.6 | −3.1 to +4.6 | 0.67 | – | 0.66 | 5 of 8 |
| 27 % of spacing − random 0 to 40 cm | −0.2 ± 1.6 | −3.8 to +3.5 | 0.92 | – | 0.92 | 4 of 8 |
| Ouchi & Fujisawa (mean 27 %) − 27 % of spacing | +0.1 ± 1.6 | −3.7 to +3.8 | 0.97 | – | 0.96 | 3 of 8 |
| lab recordings (median 6 cm) − 10 % of spacing | −1.7 ± 1.7 | −5.8 to +2.3 | 0.35 | – | 0.36 | 3 of 8 |
| 20 cm ahead − grid only | +8.4 ± 1.9 | +3.8 to +13.0 | 0.003 | – | 0.008 | 8 of 8 |

**Many distances against one.** Three pairs of codes have about the same mean look-ahead and differ in whether it is one distance per module or many: random against 20 cm, Ouchi & Fujisawa against 27 %, lab recordings against 10 %. Averaged over the three pairs, many minus one is −0.3 ± 0.9 points (95 % CI −2.5 to +1.9, p = 0.75, 3 of 8 agents higher).

### Open room after 300 M frames (follow-ups 4, 5 and 6)

The four named comparisons, Holm-corrected together:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| spacing and orientation spread − grid only | +3.3 ± 0.8 | +1.4 to +5.3 | 0.005 | 0.016 | 0.008 | 8 of 8 |
| sheared lattice − grid only | +0.1 ± 0.3 | −0.7 to +0.8 | 0.83 | 0.83 | 0.84 | 4 of 8 |
| moved fields − grid only | −1.2 ± 0.9 | −3.4 to +0.9 | 0.22 | 0.45 | 0.16 | 3 of 8 |
| Ouchi & Fujisawa + all three − Ouchi & Fujisawa (mean 27 %) | +8.8 ± 1.2 | +5.9 to +11.8 | < 0.001 | < 0.001 | 0.008 | 8 of 8 |

All 18 codes against the grid-only code. The eight codes of the 600 M block are read here at 300 M:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 26.1 ± 1.3 | – | – | – | – | – |
| spacing and orientation spread (`gcvar`) | 8 | 29.4 ± 1.6 | +3.3 ± 0.8 | +1.4 to +5.3 | 0.005 | 0.016 | 8 of 8 |
| spread × 3 (`gcvar3`) | 8 | 41.7 ± 3.7 | +15.7 ± 2.7 | +9.2 to +22.1 | < 0.001 | – | 8 of 8 |
| sheared lattice (`gcshear`) | 8 | 26.1 ± 1.4 | +0.1 ± 0.3 | −0.7 to +0.8 | 0.83 | 0.83 | 4 of 8 |
| moved fields (`gcjit`) | 8 | 24.8 ± 0.5 | −1.2 ± 0.9 | −3.4 to +0.9 | 0.22 | 0.45 | 3 of 8 |
| one module (`m1`) | 8 | 20.7 ± 0.1 | −5.3 ± 1.3 | −8.5 to −2.2 | 0.005 | – | 0 of 8 |
| one module + spread (`m1var`) | 8 | 47.6 ± 2.5 | +21.5 ± 3.0 | +14.4 to +28.5 | < 0.001 | – | 8 of 8 |
| 20 cm ahead (`u20`) | 8 | 30.1 ± 1.6 | +4.0 ± 1.1 | +1.5 to +6.6 | 0.007 | – | 8 of 8 |
| 10 % of spacing (`prop10`) | 8 | 27.1 ± 1.2 | +1.0 ± 0.2 | +0.6 to +1.5 | 0.001 | – | 8 of 8 |
| 27 % of spacing (`prop27`) | 8 | 29.9 ± 1.3 | +3.8 ± 1.1 | +1.3 to +6.4 | 0.009 | – | 7 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 30.1 ± 1.4 | +4.0 ± 1.0 | +1.7 to +6.3 | 0.004 | – | 8 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 38.9 ± 1.5 | +12.9 ± 1.5 | +9.2 to +16.5 | < 0.001 | – | 8 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 26.7 ± 0.8 | +0.7 ± 0.8 | −1.3 to +2.7 | 0.46 | – | 6 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 29.5 ± 1.3 | +3.5 ± 1.0 | +1.2 to +5.7 | 0.009 | – | 7 of 8 |
| 10 and 30 cm (`two`) | 8 | 29.0 ± 1.3 | +2.9 ± 0.5 | +1.8 to +4.0 | < 0.001 | – | 8 of 8 |
| 20 cm sideways (`side`) | 8 | 27.9 ± 1.4 | +1.8 ± 0.9 | −0.2 to +3.9 | 0.073 | – | 6 of 8 |
| 20 cm, 30° left or right (`lr30`) | 8 | 30.4 ± 1.4 | +4.4 ± 0.9 | +2.2 to +6.5 | 0.002 | – | 8 of 8 |
| all cells 20 cm ahead (`p100`) | 8 | 34.2 ± 1.6 | +8.1 ± 1.1 | +5.5 to +10.7 | < 0.001 | – | 8 of 8 |

The codes with predictive cells against the 20 cm code:

| code | agents | training score ± SEM | difference to 20 cm ahead ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| 20 cm ahead (`u20`) | 8 | 30.1 ± 1.6 | – | – | – | – | – |
| 10 % of spacing (`prop10`) | 8 | 27.1 ± 1.2 | −3.0 ± 1.1 | −5.6 to −0.5 | 0.025 | – | 0 of 8 |
| 27 % of spacing (`prop27`) | 8 | 29.9 ± 1.3 | −0.2 ± 1.1 | −2.9 to +2.5 | 0.86 | – | 3 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 30.1 ± 1.4 | −0.0 ± 0.6 | −1.5 to +1.4 | 0.96 | – | 3 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 38.9 ± 1.5 | +8.8 ± 1.7 | +4.8 to +12.8 | 0.001 | – | 8 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 26.7 ± 0.8 | −3.4 ± 1.0 | −5.7 to −1.1 | 0.011 | – | 0 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 29.5 ± 1.3 | −0.6 ± 0.8 | −2.6 to +1.4 | 0.50 | – | 2 of 8 |
| 10 and 30 cm (`two`) | 8 | 29.0 ± 1.3 | −1.1 ± 0.8 | −3.0 to +0.7 | 0.19 | – | 3 of 8 |
| 20 cm sideways (`side`) | 8 | 27.9 ± 1.4 | −2.2 ± 0.9 | −4.4 to +0.0 | 0.050 | – | 1 of 8 |
| 20 cm, 30° left or right (`lr30`) | 8 | 30.4 ± 1.4 | +0.3 ± 0.5 | −1.0 to +1.6 | 0.58 | – | 5 of 8 |
| all cells 20 cm ahead (`p100`) | 8 | 34.2 ± 1.6 | +4.0 ± 0.8 | +2.3 to +5.8 | 0.001 | – | 8 of 8 |

Further comparisons, descriptive and not corrected:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| spread × 3 − grid only | +15.7 ± 2.7 | +9.2 to +22.1 | < 0.001 | – | 0.008 | 8 of 8 |
| one module + spread − one module | +26.8 ± 2.5 | +20.9 to +32.8 | < 0.001 | – | 0.008 | 8 of 8 |
| one module − grid only | −5.3 ± 1.3 | −8.5 to −2.2 | 0.005 | – | 0.008 | 0 of 8 |
| 10 and 30 cm − 20 cm ahead | −1.1 ± 0.8 | −3.0 to +0.7 | 0.19 | – | 0.17 | 3 of 8 |
| 10 and 30 cm − random 0 to 40 cm | −0.5 ± 0.8 | −2.5 to +1.4 | 0.52 | – | 0.51 | 4 of 8 |
| 20 cm, 30° left or right − 20 cm ahead | +0.3 ± 0.5 | −1.0 to +1.6 | 0.58 | – | 0.56 | 5 of 8 |
| all cells 20 cm ahead − 20 cm ahead | +4.0 ± 0.8 | +2.3 to +5.8 | 0.001 | – | 0.008 | 8 of 8 |
| 27 % of spacing − random 0 to 40 cm | +0.4 ± 0.7 | −1.4 to +2.1 | 0.63 | – | 0.62 | 5 of 8 |
| 20 cm ahead − grid only | +4.0 ± 1.1 | +1.5 to +6.6 | 0.007 | – | 0.008 | 8 of 8 |

**Is a code with spread simply more active?** No. In all 18 codes a cell has the same mean activity (0.185) and the same variation of activity (SD 0.251). The table gives two properties of the codes themselves, computed from 4,500 random places without any agent (`scripts/codes/code_stats.py`, mean of the 8 seeds). Similarity is the correlation of two population vectors. "Distant" means more than 40 cm apart, and the number is the similarity of the most alike 0.1 % of such pairs. The readout is a linear fit of x and y, tested on places it was not fitted on. An error near 100 cm means that position cannot be read out linearly at all.

| code | score after 300 M frames | similarity of the most alike distant places | error of a linear readout of position |
|---|---|---|---|
| grid only (`gc100`) | 26.1 ± 1.3 | 0.64 | 101 cm |
| spacing and orientation spread (`gcvar`) | 29.4 ± 1.6 | 0.48 | 34 cm |
| spread × 3 (`gcvar3`) | 41.7 ± 3.7 | 0.30 | 8 cm |
| sheared lattice (`gcshear`) | 26.1 ± 1.4 | 0.64 | 101 cm |
| moved fields (`gcjit`) | 24.8 ± 0.5 | 0.59 | 6 cm |
| one module (`m1`) | 20.7 ± 0.1 | 1.00 | 102 cm |
| one module + spread (`m1var`) | 47.6 ± 2.5 | 0.93 | 76 cm |
| 20 cm ahead (`u20`) | 30.1 ± 1.6 | 0.54 | 103 cm |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 30.1 ± 1.4 | 0.54 | 104 cm |
| Ouchi & Fujisawa + all three (`mecreal`) | 38.9 ± 1.5 | 0.38 | 22 cm |
| all cells 20 cm ahead (`p100`) | 34.2 ± 1.6 | 0.67 | 103 cm |

Neither orders the scores. Moved fields make position as easy to read out linearly as spread does, and they do not help. One module with spread still mixes up distant places, and it scores highest. Which property of the codes with spread the agent uses is open. What it uses them for is clearer: returning to a goal it has already found (see "Search and return" below).

**Check against the runs of October.** The grid-only and the 20 cm code were trained in October with the same seeds and settings, on other machines. New minus old at 300 M frames: grid only +0.3 ± 0.4 points (6 of 8 agents higher), 20 cm +0.3 ± 0.4 (5 of 8). A training run is not bit-reproducible across machines, so this difference is the size of pure rerun noise.

At 600 M frames the two sets are no longer the same procedure. The October runs stopped at 300 M and were then trained on from their weights with a freshly started optimizer. The runs here train to 600 M without a stop. New minus old at 600 M: grid only +0.9 ± 0.5 points (5 of 8 agents higher), 20 cm −2.1 ± 0.7 (0 of 8). The 20 cm code therefore leads the grid-only code by +8.4 ± 1.9 points here (8 of 8 agents, p = 0.003) and by +11.4 ± 1.6 in the runs of October. The two leads differ by −3.0 ± 0.8 points (95 % CI −5.0 to −1.0, p = 0.010, smaller here in 8 of 8 agents). The two sets drift apart late: the leads differ by −0.9 ± 1.6 at 400 M and by −0.8 ± 1.3 at 500 M. We did not test what causes the difference. The restart of the optimizer is the one known difference in procedure.

### Open room after 600 M frames, all 18 codes (added, not in the plan)

The ten codes of the 300 M block were trained on to 600 M frames. All 18 codes against the grid-only code:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 34.9 ± 5.2 | – | – | – | – | – |
| spacing and orientation spread (`gcvar`) | 8 | 53.6 ± 6.1 | +18.7 ± 2.2 | +13.5 to +23.8 | < 0.001 | – | 8 of 8 |
| spread × 3 (`gcvar3`) | 8 | 78.5 ± 3.8 | +43.6 ± 3.4 | +35.5 to +51.6 | < 0.001 | – | 8 of 8 |
| sheared lattice (`gcshear`) | 8 | 39.6 ± 6.8 | +4.7 ± 2.2 | −0.5 to +9.8 | 0.069 | – | 7 of 8 |
| moved fields (`gcjit`) | 8 | 36.4 ± 5.2 | +1.5 ± 1.1 | −1.2 to +4.1 | 0.23 | – | 5 of 8 |
| one module (`m1`) | 8 | 21.1 ± 0.1 | −13.8 ± 5.2 | −26.0 to −1.6 | 0.032 | – | 0 of 8 |
| one module + spread (`m1var`) | 8 | 81.0 ± 2.6 | +46.1 ± 5.7 | +32.7 to +59.5 | < 0.001 | – | 8 of 8 |
| 20 cm ahead (`u20`) | 8 | 43.3 ± 5.2 | +8.4 ± 1.9 | +3.8 to +13.0 | 0.003 | – | 8 of 8 |
| 10 % of spacing (`prop10`) | 8 | 38.0 ± 5.4 | +3.1 ± 1.6 | −0.8 to +6.9 | 0.10 | – | 6 of 8 |
| 27 % of spacing (`prop27`) | 8 | 43.9 ± 3.6 | +9.0 ± 2.7 | +2.6 to +15.4 | 0.013 | – | 7 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 43.9 ± 4.3 | +9.0 ± 2.6 | +3.0 to +15.1 | 0.010 | – | 7 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 68.9 ± 4.7 | +34.0 ± 4.1 | +24.2 to +43.7 | < 0.001 | – | 8 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 36.2 ± 4.4 | +1.3 ± 1.5 | −2.3 to +4.9 | 0.41 | – | 4 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 44.0 ± 4.6 | +9.1 ± 1.9 | +4.6 to +13.7 | 0.002 | – | 8 of 8 |
| 10 and 30 cm (`two`) | 8 | 43.0 ± 4.7 | +8.1 ± 1.7 | +4.1 to +12.1 | 0.002 | – | 8 of 8 |
| 20 cm sideways (`side`) | 8 | 38.2 ± 3.8 | +3.3 ± 2.5 | −2.7 to +9.3 | 0.23 | – | 5 of 8 |
| 20 cm, 30° left or right (`lr30`) | 8 | 47.4 ± 4.2 | +12.5 ± 2.1 | +7.5 to +17.5 | < 0.001 | – | 8 of 8 |
| all cells 20 cm ahead (`p100`) | 8 | 54.9 ± 5.5 | +20.0 ± 1.4 | +16.8 to +23.2 | < 0.001 | – | 8 of 8 |

The codes with predictive cells against the 20 cm code:

| code | agents | training score ± SEM | difference to 20 cm ahead ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| 20 cm ahead (`u20`) | 8 | 43.3 ± 5.2 | – | – | – | – | – |
| 10 % of spacing (`prop10`) | 8 | 38.0 ± 5.4 | −5.3 ± 2.2 | −10.4 to −0.2 | 0.043 | 0.11 | 2 of 8 |
| 27 % of spacing (`prop27`) | 8 | 43.9 ± 3.6 | +0.6 ± 2.1 | −4.5 to +5.6 | 0.80 | – | 5 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 43.9 ± 4.3 | +0.6 ± 2.0 | −4.0 to +5.3 | 0.76 | 0.76 | 4 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 68.9 ± 4.7 | +25.6 ± 4.2 | +15.6 to +35.5 | < 0.001 | – | 8 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 36.2 ± 4.4 | −7.1 ± 1.7 | −11.2 to −2.9 | 0.005 | 0.020 | 1 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 44.0 ± 4.6 | +0.7 ± 1.6 | −3.1 to +4.6 | 0.67 | – | 5 of 8 |
| 10 and 30 cm (`two`) | 8 | 43.0 ± 4.7 | −0.3 ± 1.7 | −4.3 to +3.6 | 0.85 | – | 5 of 8 |
| 20 cm sideways (`side`) | 8 | 38.2 ± 3.8 | −5.1 ± 2.0 | −9.7 to −0.4 | 0.036 | 0.11 | 2 of 8 |
| 20 cm, 30° left or right (`lr30`) | 8 | 47.4 ± 4.2 | +4.1 ± 1.2 | +1.3 to +6.9 | 0.010 | – | 7 of 8 |
| all cells 20 cm ahead (`p100`) | 8 | 54.9 ± 5.5 | +11.6 ± 1.7 | +7.5 to +15.7 | < 0.001 | – | 8 of 8 |

The comparisons of the 300 M block again at 600 M, descriptive and not corrected:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| spacing and orientation spread − grid only | +18.7 ± 2.2 | +13.5 to +23.8 | < 0.001 | – | 0.008 | 8 of 8 |
| spread × 3 − grid only | +43.6 ± 3.4 | +35.5 to +51.6 | < 0.001 | – | 0.008 | 8 of 8 |
| spread × 3 − spacing and orientation spread | +24.9 ± 3.9 | +15.7 to +34.0 | < 0.001 | – | 0.008 | 8 of 8 |
| sheared lattice − grid only | +4.7 ± 2.2 | −0.5 to +9.8 | 0.069 | – | 0.070 | 7 of 8 |
| moved fields − grid only | +1.5 ± 1.1 | −1.2 to +4.1 | 0.23 | – | 0.23 | 5 of 8 |
| Ouchi & Fujisawa + all three − Ouchi & Fujisawa (mean 27 %) | +25.0 ± 3.1 | +17.7 to +32.2 | < 0.001 | – | 0.008 | 8 of 8 |
| one module − grid only | −13.8 ± 5.2 | −26.0 to −1.6 | 0.032 | – | 0.008 | 0 of 8 |
| one module + spread − one module | +59.9 ± 2.7 | +53.6 to +66.2 | < 0.001 | – | 0.008 | 8 of 8 |
| one module + spread − grid only | +46.1 ± 5.7 | +32.7 to +59.5 | < 0.001 | – | 0.008 | 8 of 8 |
| 10 and 30 cm − 20 cm ahead | −0.3 ± 1.7 | −4.3 to +3.6 | 0.85 | – | 0.94 | 5 of 8 |
| 10 and 30 cm − random 0 to 40 cm | −1.0 ± 1.4 | −4.3 to +2.2 | 0.47 | – | 0.45 | 3 of 8 |
| 20 cm, 30° left or right − 20 cm ahead | +4.1 ± 1.2 | +1.3 to +6.9 | 0.010 | – | 0.023 | 7 of 8 |
| all cells 20 cm ahead − 20 cm ahead | +11.6 ± 1.7 | +7.5 to +15.7 | < 0.001 | – | 0.008 | 8 of 8 |

![all lattice codes at 600 M](figures/open_lattice_600.png)

*Open room after 600 million frames, the codes of Figure 7 of the short page. Read it like that figure.*

### Door room after 600 M frames

The three named comparisons, Holm-corrected together:

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| 20 cm ahead − grid only | +3.3 ± 1.7 | −0.6 to +7.3 | 0.087 | 0.26 | 0.10 | 6 of 8 |
| 10 % of spacing − 20 cm ahead | −2.0 ± 1.3 | −5.0 to +1.0 | 0.15 | 0.31 | 0.18 | 3 of 8 |
| Ouchi & Fujisawa (mean 27 %) − 20 cm ahead | +3.0 ± 2.1 | −1.9 to +8.0 | 0.19 | 0.31 | 0.20 | 6 of 8 |

All six codes against the 20 cm code:

| code | agents | training score ± SEM | difference to 20 cm ahead ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 51.9 ± 1.7 | −3.3 ± 1.7 | −7.3 to +0.6 | 0.087 | – | 2 of 8 |
| 20 cm ahead (`u20`) | 8 | 55.2 ± 1.7 | – | – | – | – | – |
| 10 % of spacing (`prop10`) | 8 | 53.2 ± 1.8 | −2.0 ± 1.3 | −5.0 to +1.0 | 0.15 | 0.31 | 3 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 58.2 ± 2.1 | +3.0 ± 2.1 | −1.9 to +8.0 | 0.19 | 0.31 | 6 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 51.3 ± 3.0 | −3.8 ± 2.9 | −10.8 to +3.1 | 0.23 | – | 4 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 57.4 ± 1.0 | +2.2 ± 2.1 | −2.7 to +7.1 | 0.33 | – | 5 of 8 |

The same against the grid-only code:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 51.9 ± 1.7 | – | – | – | – | – |
| 20 cm ahead (`u20`) | 8 | 55.2 ± 1.7 | +3.3 ± 1.7 | −0.6 to +7.3 | 0.087 | 0.26 | 6 of 8 |
| 10 % of spacing (`prop10`) | 8 | 53.2 ± 1.8 | +1.3 ± 1.9 | −3.3 to +5.9 | 0.52 | – | 5 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 58.2 ± 2.1 | +6.4 ± 2.3 | +1.0 to +11.7 | 0.026 | – | 6 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 51.3 ± 3.0 | −0.5 ± 3.7 | −9.2 to +8.2 | 0.89 | – | 5 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 57.4 ± 1.0 | +5.5 ± 1.8 | +1.3 to +9.7 | 0.018 | – | 8 of 8 |

After 300 M frames, with the agents that get no code (3 agents, trained for 300 M frames only):

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| no code (`none`) | 3 | 7.8 ± 0.8 | −24.5 ± 2.0 | −33.2 to −15.9 | 0.007 | – | 0 of 3 |
| grid only (`gc100`) | 8 | 34.9 ± 1.3 | – | – | – | – | – |
| 20 cm ahead (`u20`) | 8 | 38.7 ± 1.0 | +3.8 ± 0.9 | +1.6 to +6.0 | 0.005 | – | 7 of 8 |
| 10 % of spacing (`prop10`) | 8 | 35.5 ± 1.4 | +0.6 ± 1.4 | −2.8 to +4.0 | 0.69 | – | 4 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 36.5 ± 2.3 | +1.6 ± 2.8 | −5.1 to +8.3 | 0.59 | – | 6 of 8 |
| lab recordings (median 6 cm) (`gard`) | 8 | 32.4 ± 1.4 | −2.6 ± 2.3 | −8.1 to +2.9 | 0.30 | – | 3 of 8 |
| random 0 to 40 cm (`rand`) | 8 | 34.5 ± 2.9 | −0.4 ± 2.3 | −5.8 to +4.9 | 0.85 | – | 4 of 8 |

![learning curves](figures/curves.png)

*Score during training in the open room and the door room, for the codes of follow-ups 1 and 3. Line: average of the 8 agents. Shaded band: how uncertain that average is. Grey: the agents that get no code (3 agents, 300 M frames).*

**Does the room change which code is better?** The difference 10 % minus 20 cm in the door room, minus the same difference in the open room, agent by agent: +3.3 ± 2.3 points (95 % CI −2.2 to +8.9, p = 0.20).

**Spread in the door room (added, not in the plan).** Spread × 3 and the Ouchi & Fujisawa code with spread, shear and moved fields, 8 agents each, 600 M frames:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 51.9 ± 1.7 | – | – | – | – | – |
| spread × 3 (`gcvar3`) | 8 | 60.9 ± 2.2 | +9.0 ± 3.2 | +1.5 to +16.6 | 0.026 | – | 7 of 8 |
| 20 cm ahead (`u20`) | 8 | 55.2 ± 1.7 | +3.3 ± 1.7 | −0.6 to +7.3 | 0.087 | 0.26 | 6 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 58.2 ± 2.1 | +6.4 ± 2.3 | +1.0 to +11.7 | 0.026 | – | 6 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 63.7 ± 2.9 | +11.9 ± 3.0 | +4.9 to +18.8 | 0.005 | – | 7 of 8 |

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| spread × 3 − grid only | +9.0 ± 3.2 | +1.5 to +16.6 | 0.026 | – | 0.023 | 7 of 8 |
| Ouchi & Fujisawa + all three − Ouchi & Fujisawa (mean 27 %) | +5.5 ± 3.8 | −3.6 to +14.6 | 0.19 | – | 0.18 | 6 of 8 |
| Ouchi & Fujisawa + all three − grid only | +11.9 ± 3.0 | +4.9 to +18.8 | 0.005 | – | 0.016 | 7 of 8 |

**Trips through the door.** The trained agents were tested for 200 episodes in the door room. Every trip to a goal the agent had already found once was sorted by whether the start and the goal lie on the same side of the wall.

| | grid only | 20 cm ahead | 10 % of spacing | Ouchi & Fujisawa (mean 27 %) | lab recordings (median 6 cm) | random 0 to 40 cm | grid only − 20 cm ahead | 10 % of spacing − 20 cm ahead | Ouchi & Fujisawa (mean 27 %) − 20 cm ahead | lab recordings (median 6 cm) − 20 cm ahead | random 0 to 40 cm − 20 cm ahead |
|---|---|---|---|---|---|---|---|---|---|---|---|
| test score | 50.66 | 53.79 | 52.29 | 57.62 | 51.16 | 58.01 | −3.12 ± 2.09 (p 0.18) | −1.50 ± 2.47 (p 0.56) | +3.84 ± 2.85 (p 0.22) | −2.63 ± 2.30 (p 0.29) | +4.22 ± 3.26 (p 0.24) |
| goal reached, same side (share of trips) | 0.89 | 0.90 | 0.91 | 0.90 | 0.89 | 0.90 | −0.01 ± 0.01 (p 0.19) | +0.00 ± 0.01 (p 0.61) | −0.00 ± 0.01 (p 0.55) | −0.01 ± 0.01 (p 0.15) | −0.00 ± 0.01 (p 0.99) |
| goal reached, through the door (share of trips) | 0.83 | 0.84 | 0.85 | 0.84 | 0.84 | 0.84 | −0.01 ± 0.01 (p 0.41) | +0.01 ± 0.01 (p 0.25) | +0.00 ± 0.01 (p 0.66) | −0.00 ± 0.01 (p 0.81) | +0.01 ± 0.01 (p 0.54) |
| steps to the goal, same side | 108.76 | 104.63 | 100.92 | 104.05 | 105.98 | 103.17 | +4.13 ± 4.05 (p 0.34) | −3.72 ± 3.08 (p 0.27) | −0.58 ± 5.52 (p 0.92) | +1.35 ± 4.65 (p 0.78) | −1.46 ± 5.35 (p 0.79) |
| steps to the goal, through the door | 167.36 | 162.01 | 156.43 | 164.81 | 168.40 | 164.09 | +5.35 ± 6.08 (p 0.41) | −5.57 ± 5.86 (p 0.37) | +2.80 ± 8.35 (p 0.75) | +6.39 ± 9.77 (p 0.53) | +2.08 ± 7.15 (p 0.78) |
| share of steps pushing against a wall | 0.09 | 0.07 | 0.06 | 0.08 | 0.09 | 0.05 | +0.02 ± 0.01 (p 0.32) | −0.02 ± 0.02 (p 0.44) | +0.00 ± 0.02 (p 0.82) | +0.01 ± 0.02 (p 0.43) | −0.02 ± 0.02 (p 0.35) |

### Tests of the final networks and lesions

Each final network was tested for 200 episodes. The lesion columns give the change of the test score when part of the code is switched off at test time. A negative number means the agent got worse.

- **Predictive cells off.** The 169 predictive cells are silenced. The number is the loss beyond that of silencing 169 random cells (mean of three random sets).
- **Look-aheads set to zero.** The predictive cells keep firing but for the agent's own place.
- **Whole code off** and **goal code off** silence the current code or the remembered goal code.

Open room, 600 M frames:

| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |
|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 35.7 ± 5.0 | – | – | −26.0 ± 5.9 | −5.8 ± 3.9 |
| 20 cm ahead (`u20`) | 8 | 41.0 ± 6.4 | −11.3 ± 3.7 | −20.3 ± 5.2 | −30.4 ± 7.2 | −8.5 ± 6.0 |
| 10 % of spacing (`prop10`) | 8 | 36.4 ± 6.9 | −7.1 ± 1.5 | −6.1 ± 1.2 | −28.3 ± 7.4 | −6.7 ± 6.3 |
| 27 % of spacing (`prop27`) | 8 | 43.7 ± 3.4 | −8.0 ± 2.8 | −24.9 ± 1.9 | −33.1 ± 5.0 | −12.1 ± 3.1 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 45.7 ± 5.0 | −13.2 ± 2.2 | −25.9 ± 3.0 | −35.3 ± 4.1 | −12.3 ± 4.2 |
| lab recordings (median 6 cm) (`gard`) | 8 | 37.3 ± 4.9 | −6.2 ± 1.5 | −7.0 ± 1.7 | −25.7 ± 5.7 | −6.6 ± 4.0 |
| random 0 to 40 cm (`rand`) | 8 | 45.1 ± 4.2 | −7.9 ± 2.9 | −21.7 ± 2.7 | −34.7 ± 5.1 | −11.5 ± 4.2 |
| 20 cm sideways (`side`) | 8 | 39.5 ± 4.3 | −4.5 ± 1.6 | −16.6 ± 2.0 | −32.6 ± 3.6 | −7.9 ± 3.6 |

Open room, 300 M frames:

| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |
|---|---|---|---|---|---|---|
| spacing and orientation spread (`gcvar`) | 8 | 31.1 ± 2.2 | – | – | −16.2 ± 2.8 | −2.1 ± 1.6 |
| spread × 3 (`gcvar3`) | 8 | 43.6 ± 4.5 | – | – | −34.3 ± 3.9 | −11.0 ± 4.2 |
| sheared lattice (`gcshear`) | 8 | 27.5 ± 1.5 | – | – | −14.9 ± 2.7 | −0.6 ± 1.0 |
| moved fields (`gcjit`) | 8 | 26.2 ± 0.6 | – | – | −6.9 ± 1.1 | +0.7 ± 0.6 |
| one module (`m1`) | 8 | 21.3 ± 0.4 | – | – | −2.9 ± 1.1 | +0.3 ± 0.5 |
| one module + spread (`m1var`) | 8 | 52.3 ± 2.7 | – | – | −34.1 ± 2.4 | −21.5 ± 2.4 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 39.2 ± 1.4 | −10.8 ± 1.6 | −20.8 ± 1.8 | −33.1 ± 2.1 | −5.8 ± 1.6 |
| 10 and 30 cm (`two`) | 8 | 28.6 ± 1.9 | −5.0 ± 1.8 | −10.0 ± 2.6 | −14.9 ± 3.1 | +0.4 ± 1.4 |
| 20 cm, 30° left or right (`lr30`) | 8 | 31.2 ± 1.7 | −7.0 ± 1.7 | −13.8 ± 2.1 | −16.8 ± 3.1 | +0.6 ± 1.3 |
| all cells 20 cm ahead (`p100`) | 8 | 34.9 ± 1.6 | – | −19.4 ± 1.1 | −21.6 ± 1.6 | −2.7 ± 1.5 |

The same codes after 600 M frames (added):

| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |
|---|---|---|---|---|---|---|
| spacing and orientation spread (`gcvar`) | 8 | 52.9 ± 5.8 | – | – | −43.6 ± 5.5 | −20.5 ± 5.7 |
| spread × 3 (`gcvar3`) | 8 | 83.4 ± 4.1 | – | – | −78.7 ± 4.0 | −48.1 ± 3.5 |
| sheared lattice (`gcshear`) | 8 | 43.1 ± 7.9 | – | – | −33.4 ± 8.3 | −12.0 ± 6.9 |
| moved fields (`gcjit`) | 8 | 38.2 ± 5.7 | – | – | −27.5 ± 5.7 | −7.0 ± 4.7 |
| one module (`m1`) | 8 | 21.4 ± 0.6 | – | – | −3.1 ± 0.8 | +0.8 ± 0.3 |
| one module + spread (`m1var`) | 8 | 76.7 ± 6.2 | – | – | −72.1 ± 6.7 | −41.9 ± 5.7 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 69.5 ± 5.0 | −8.5 ± 4.0 | −36.3 ± 2.3 | −65.0 ± 5.5 | −34.0 ± 5.3 |
| 10 and 30 cm (`two`) | 8 | 43.3 ± 4.9 | −9.7 ± 2.0 | −22.1 ± 2.8 | −35.5 ± 5.3 | −9.9 ± 4.7 |
| 20 cm, 30° left or right (`lr30`) | 8 | 49.7 ± 4.6 | −8.5 ± 1.9 | −26.1 ± 3.0 | −39.9 ± 5.5 | −14.2 ± 4.5 |
| all cells 20 cm ahead (`p100`) | 8 | 53.8 ± 5.8 | – | −24.7 ± 2.5 | −45.9 ± 6.1 | −21.3 ± 5.8 |


Door room, 600 M frames:

| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |
|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 49.9 ± 1.5 | – | – | −46.8 ± 1.4 | −14.9 ± 0.7 |
| 20 cm ahead (`u20`) | 8 | 54.0 ± 2.1 | −14.0 ± 2.6 | −23.4 ± 2.2 | −50.5 ± 2.6 | −19.7 ± 1.8 |
| 10 % of spacing (`prop10`) | 8 | 52.9 ± 1.9 | −9.1 ± 2.0 | −5.0 ± 0.4 | −50.1 ± 2.0 | −16.4 ± 1.3 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 57.5 ± 2.8 | −10.4 ± 1.8 | −23.5 ± 1.4 | −54.6 ± 2.9 | −20.1 ± 2.0 |
| lab recordings (median 6 cm) (`gard`) | 8 | 51.5 ± 3.0 | −8.0 ± 2.6 | −6.1 ± 1.1 | −48.9 ± 2.8 | −16.9 ± 1.7 |
| random 0 to 40 cm (`rand`) | 8 | 57.7 ± 1.5 | −6.7 ± 2.7 | −18.9 ± 2.1 | −53.4 ± 1.5 | −18.7 ± 1.3 |

**Search and return.** The same tests record two more things: the step at which the agent first reaches the goal in an episode of 1,350 steps (the search), and how many goals per 1,000 steps it reaches after that (the returns). The goal code is zero until the first goal of an episode, so an agent with the goal code switched off is in the state of an agent that is still searching. Open room, 600 M frames:

| code | test score ± SEM | step of the first goal ± SEM | goals per 1000 steps after it ± SEM | the same, goal code off | test score, goal code off |
|---|---|---|---|---|---|
| grid only (`gc100`) | 35.7 ± 5.0 | 483 ± 15 | 3.04 ± 0.57 | 2.36 ± 0.13 | 29.8 |
| spacing and orientation spread (`gcvar`) | 52.9 ± 5.8 | 491 ± 8 | 5.05 ± 0.68 | 2.65 ± 0.10 | 32.4 |
| spread × 3 (`gcvar3`) | 83.4 ± 4.1 | 451 ± 10 | 8.16 ± 0.47 | 2.81 ± 0.11 | 35.3 |
| sheared lattice (`gcshear`) | 43.1 ± 7.9 | 479 ± 9 | 3.82 ± 0.92 | 2.46 ± 0.14 | 31.1 |
| moved fields (`gcjit`) | 38.2 ± 5.7 | 490 ± 11 | 3.36 ± 0.70 | 2.53 ± 0.14 | 31.2 |
| one module (`m1`) | 21.4 ± 0.6 | 597 ± 15 | 1.65 ± 0.04 | 1.76 ± 0.04 | 22.2 |
| one module + spread (`m1var`) | 76.7 ± 6.2 | 501 ± 12 | 7.86 ± 0.61 | 2.96 ± 0.14 | 34.8 |
| 20 cm ahead (`u20`) | 41.0 ± 6.4 | 493 ± 18 | 3.63 ± 0.65 | 2.72 ± 0.07 | 32.6 |
| 10 % of spacing (`prop10`) | 36.4 ± 6.9 | 504 ± 10 | 3.20 ± 0.75 | 2.46 ± 0.10 | 29.7 |
| 27 % of spacing (`prop27`) | 43.7 ± 3.4 | 498 ± 9 | 4.06 ± 0.44 | 2.63 ± 0.11 | 31.6 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 45.7 ± 5.0 | 491 ± 13 | 4.11 ± 0.54 | 2.74 ± 0.11 | 33.3 |
| Ouchi & Fujisawa + all three (`mecreal`) | 69.5 ± 5.0 | 474 ± 10 | 6.86 ± 0.60 | 2.98 ± 0.06 | 35.5 |
| lab recordings (median 6 cm) (`gard`) | 37.3 ± 4.9 | 497 ± 7 | 3.24 ± 0.58 | 2.45 ± 0.15 | 30.7 |
| random 0 to 40 cm (`rand`) | 45.1 ± 4.2 | 496 ± 7 | 4.23 ± 0.52 | 2.83 ± 0.10 | 33.6 |
| 10 and 30 cm (`two`) | 43.3 ± 4.9 | 480 ± 10 | 3.86 ± 0.54 | 2.74 ± 0.11 | 33.4 |
| 20 cm sideways (`side`) | 39.5 ± 4.3 | 491 ± 15 | 3.49 ± 0.47 | 2.56 ± 0.10 | 31.6 |
| 20 cm, 30° left or right (`lr30`) | 49.7 ± 4.6 | 464 ± 9 | 4.59 ± 0.56 | 2.90 ± 0.06 | 35.5 |
| all cells 20 cm ahead (`p100`) | 53.8 ± 5.8 | 503 ± 20 | 5.24 ± 0.66 | 2.74 ± 0.11 | 32.4 |

The first goal comes about equally late with every code but the single module without spread. The codes differ in the returns. With the goal code off the returns of those 17 codes lie between 2.4 and 3.0 per 1,000 steps, and their scores between 29.7 and 35.5 points. A small lead remains: spread × 3 is still 5.5 points and 0.44 returns per 1,000 steps ahead of the grid-only code. So most of the gain needs the goal code, and a small part does not. The step of the first goal is too coarse a measure to exclude a small gain in the search. The lesion is a test of trained networks. It shows that the lead of a code needs the goal code. It does not show how the network uses it.

### Trainable look-aheads (follow-up 7)

Look-ahead of each module at the end of training, mean ± SEM over agents, and as a share of the module's spacing. The control runs (one per row) learn from a gradient with scrambled signs.

| room | start | agents | 40 cm module | 57 cm module | 81 cm module | 115 cm module |
|---|---|---|---|---|---|---|
| open room | start at 0 cm | 4 | 10.3 ± 0.5 cm (26 %) | 9.8 ± 1.8 cm (17 %) | 15.6 ± 0.5 cm (19 %) | 9.3 ± 3.1 cm (8 %) |
| open room | start at 20 cm | 4 | 16.6 ± 0.4 cm (42 %) | 18.0 ± 0.6 cm (32 %) | 18.6 ± 0.6 cm (23 %) | 25.6 ± 0.4 cm (22 %) |
| open room | control, start at 0 cm | 1 | −0.6 cm | −1.1 cm | −3.0 cm | 0.7 cm |
| open room | control, start at 20 cm | 1 | 19.8 cm | 19.3 cm | 20.0 cm | 21.1 cm |
| door room | start at 0 cm | 4 | 11.4 ± 0.4 cm (28 %) | 12.7 ± 0.5 cm (22 %) | 15.5 ± 0.4 cm (19 %) | 16.8 ± 0.6 cm (15 %) |
| door room | start at 20 cm | 4 | 17.1 ± 0.4 cm (43 %) | 18.5 ± 0.3 cm (33 %) | 19.4 ± 0.1 cm (24 %) | 24.6 ± 0.3 cm (21 %) |
| door room | control, start at 0 cm | 1 | −2.2 cm | 2.2 cm | −1.7 cm | −2.9 cm |
| door room | control, start at 20 cm | 1 | 19.0 cm | 19.8 cm | 17.5 cm | 23.1 cm |

Score of the agents with a trainable code against the agents with a fixed code and the same seeds:

| room | frames | trainable code | score ± SEM | fixed code | difference ± SEM | 95 % CI | agents higher |
|---|---|---|---|---|---|---|---|
| open room | 600 M | start at 0 cm | 37.7 ± 4.6 | grid only | +4.9 ± 2.3 | −2.5 to +12.2 | 3 of 4 |
| open room | 600 M | start at 0 cm | 37.7 ± 4.6 | 20 cm ahead | −4.3 ± 2.3 | −11.5 to +3.0 | 1 of 4 |
| open room | 600 M | start at 20 cm | 45.9 ± 4.1 | 20 cm ahead | +3.9 ± 3.2 | −6.4 to +14.3 | 3 of 4 |
| door room | 600 M | start at 0 cm | 57.5 ± 2.5 | grid only | +6.5 ± 1.3 | +2.2 to +10.8 | 4 of 4 |
| door room | 600 M | start at 0 cm | 57.5 ± 2.5 | 20 cm ahead | +3.5 ± 2.3 | −3.8 to +10.7 | 4 of 4 |
| door room | 600 M | start at 20 cm | 54.7 ± 2.6 | 20 cm ahead | +0.6 ± 3.4 | −10.3 to +11.6 | 3 of 4 |

**One look-ahead vector per cell (exploratory, not in the plan).** All 512 cells of the grid-only code get their own forward and sideways look-ahead, starting at zero.

| run | room | frames | forward, mean ± SD over cells | sideways, mean ± SD | forward mean per module (40 / 57 / 81 / 115 cm) |
|---|---|---|---|---|---|
| control, agent 1 | door | 300 M | −0.1 ± 1.6 cm | −0.1 ± 1.5 cm | +0.0 / +0.1 / −0.2 / −0.2 cm |
| control, agent 1 | open | 300 M | +0.0 ± 1.4 cm | −0.1 ± 1.5 cm | −0.0 / +0.2 / +0.0 / −0.1 cm |
| trained, agent 1 | door | 300 M | +2.5 ± 3.6 cm | +0.5 ± 3.1 cm | +1.0 / +2.4 / +4.2 / +2.4 cm |
| trained, agent 2 | door | 300 M | +3.1 ± 3.4 cm | +0.5 ± 3.5 cm | +1.8 / +2.4 / +3.9 / +4.3 cm |
| trained, agent 1 | open | 300 M | +2.0 ± 4.5 cm | +0.9 ± 2.5 cm | +1.3 / +0.2 / +7.7 / −1.5 cm |
| trained, agent 2 | open | 300 M | +2.3 ± 3.1 cm | +0.7 ± 3.2 cm | +1.7 / +0.1 / +4.6 / +2.9 cm |

### Trainable spacing and orientation (added on 28 November)

Planned in [PLAN.md](PLAN.md) after the first write-up and before these runs were started. Three of the reading rules were added about an hour after the launch, before any score was looked at. The code starts as the regular grid. Every cell has two trainable numbers that start at zero: the change of its spacing, as a fraction of the module spacing and kept within ± 50 %, and the change of its orientation. The cell's whole map is scaled and turned about the centre of the room, so the fixed spread codes are members of the same family, with the same phases. The two numbers are trained with the policy by the same loss, through the current code and the remembered goal code, with their own learning rate and no gradient clipping. Two step sizes: learning rate 1e-4 ("small steps") and 3e-4 ("large steps", the policy's own learning rate), the same for spacing and orientation. In the control of each step size the sign of every number's gradient is scrambled at every update. It takes steps of the same size in directions that do not last, so it is a code with slowly growing random spread.

Spread within a module at 600 M frames (SD over the 128 cells of a module, mean of the four modules), and the training score. "Both together" is the SD of the distance by which a firing field 1 m from the centre of the room is moved.

| arm | agents | spacing SD (% of spacing) | orientation SD (degrees) | both together (cm at 1 m) | score ± SEM | score minus regular grid ± SEM | 95 % CI | agents higher |
|---|---|---|---|---|---|---|---|---|
| small steps, random direction (`lgridX`) | 8 | 2.15 ± 0.02 | 1.23 ± 0.02 | 3.04 ± 0.03 | 32.6 ± 3.9 | −2.3 ± 1.9 | −6.8 to +2.1 | 3 of 8 |
| small steps, trained (`lgrid`) | 8 | 5.35 ± 0.27 | 2.55 ± 0.13 | 6.97 ± 0.32 | 52.7 ± 7.2 | +17.8 ± 4.3 | +7.5 to +28.0 | 8 of 8 |
| large steps, random direction (`lgrid3X`) | 8 | 6.41 ± 0.07 | 3.61 ± 0.04 | 8.99 ± 0.04 | 43.4 ± 6.3 | +8.5 ± 2.5 | +2.6 to +14.3 | 7 of 8 |
| large steps, trained (`lgrid3`) | 8 | 10.49 ± 0.28 | 5.88 ± 0.26 | 14.68 ± 0.51 | 71.4 ± 3.7 | +36.5 ± 3.0 | +29.5 to +43.6 | 8 of 8 |
| fixed: grid only (`gc100`) | 8 | 0 | 0 | 0.0 | 34.9 ± 5.2 | – | – | – |
| fixed: spacing and orientation spread (`gcvar`) | 8 | 6 | 1 | 6.2 | 53.6 ± 6.1 | – | – | – |
| fixed: spread × 3 (`gcvar3`) | 8 | 18 | 3 | 18.7 | 78.5 ± 3.8 | – | – | – |

Per module (spacing 40, 57, 81 and 115 cm):

| arm | spacing SD per module (%) | orientation SD per module (degrees) | cells at the ± 50 % limit |
|---|---|---|---|
| small steps, random direction | 2.06, 2.10, 2.25, 2.18 | 1.21, 1.23, 1.24, 1.25 | 0.00 % |
| small steps, trained | 3.35, 5.38, 5.79, 6.86 | 1.77, 2.04, 2.84, 3.55 | 0.00 % |
| large steps, random direction | 6.51, 6.26, 6.51, 6.34 | 3.63, 3.61, 3.70, 3.49 | 0.00 % |
| large steps, trained | 7.26, 9.08, 10.26, 15.35 | 4.25, 4.85, 6.03, 8.38 | 0.10 % |

The trained spread against its control, paired within seed. Every entry is a mean over the agents with its 95 % interval. "Multiple of the control" is the mean of the per-agent ratios. Noise alone gives a trained run a ratio of up to about 1.15, so the spread counts as above the control only if the ratio, with its interval, lies above 1.2. "Spread beyond chance" is √(trained² − 1.3 × control²) per agent, from the mean of the four module SDs, and 0 where that is negative. The balance is its spacing part over its orientation part in units of field displacement: 1 if the two are equal, as chance gives, and 3.4 in a recorded module.

| | small steps | large steps |
|---|---|---|
| spacing SD, trained as a multiple of the control | 2.49 (2.20 to 2.78) | 1.64 (1.52 to 1.76) |
| orientation SD, trained as a multiple of the control | 2.07 (1.85 to 2.28) | 1.63 (1.47 to 1.79) |
| spread beyond chance, spacing (% of spacing) | 4.74 (4.02 to 5.45) | 7.46 (6.35 to 8.56) |
| spread beyond chance, orientation (degrees) | 2.12 (1.76 to 2.48) | 4.13 (3.21 to 5.05) |
| balance of the two, spacing over orientation | 1.31 (1.08 to 1.53) | 1.08 (0.92 to 1.23) |
| spread beyond chance at 500 M frames, spacing (%) | 4.16 (3.58 to 4.75) | 7.04 (6.14 to 7.94) |
| spread beyond chance at 500 M frames, orientation (degrees) | 1.77 (1.48 to 2.06) | 3.94 (3.22 to 4.67) |
| rise since then, spacing (%) | +0.58 (+0.42 to +0.73) | +0.42 (+0.12 to +0.72) |
| rise since then, orientation (degrees) | +0.35 (+0.27 to +0.43) | +0.18 (−0.07 to +0.44) |

Three times the steps, three times the spread? Large steps over small steps, mean of the per-agent ratios with its 95 % interval:

| large steps over small steps | spacing SD | orientation SD |
|---|---|---|
| control | 2.98 (2.94 to 3.03) | 2.93 (2.81 to 3.06) |
| trained | 2.00 (1.73 to 2.27) | 2.33 (2.06 to 2.59) |
| trained, the part beyond chance | 1.62 (1.27 to 1.97) | 1.96 (1.53 to 2.38) |

Mean spacing change of each module: mean over the agents, 95 % interval, and the number of agents with a positive change. It counts only if it has the same sign across the agents. Module orientations differ from seed to seed, so the orientation change of a module is given as a size.

| arm | 40 cm | 57 cm | 81 cm | 115 cm | size of the orientation change per module (degrees) |
|---|---|---|---|---|---|
| small steps, random direction | −0.06 % (−0.24 to +0.12), 2 of 8 | −0.01 % (−0.25 to +0.22), 4 of 8 | −0.03 % (−0.15 to +0.09), 5 of 8 | +0.03 % (−0.16 to +0.21), 4 of 8 | 0.06, 0.11, 0.11, 0.09 |
| small steps, trained | +0.66 % (+0.03 to +1.29), 6 of 8 | +2.32 % (−0.70 to +5.33), 6 of 8 | +6.08 % (+3.70 to +8.47), 8 of 8 | +1.84 % (+1.29 to +2.40), 8 of 8 | 0.43, 0.41, 1.74, 1.34 |
| large steps, random direction | −0.09 % (−0.46 to +0.28), 2 of 8 | −0.11 % (−0.46 to +0.24), 3 of 8 | −0.36 % (−0.94 to +0.23), 3 of 8 | −0.08 % (−0.47 to +0.32), 3 of 8 | 0.28, 0.22, 0.45, 0.27 |
| large steps, trained | +3.40 % (+2.32 to +4.48), 8 of 8 | +6.04 % (+1.38 to +10.70), 8 of 8 | +9.39 % (+7.47 to +11.30), 8 of 8 | +9.37 % (+7.79 to +10.95), 8 of 8 | 0.88, 0.59, 1.92, 1.68 |

All paired comparisons, first minus second within seed. None is a planned test. The two marked "named" are the ones the plan singles out, trained minus control at each step size. They are estimates like the rest, so no correction is applied.

| comparison | first | second | difference ± SEM | 95 % CI | p | agents higher |
|---|---|---|---|---|---|---|
| spacing SD (%), small steps: trained − control | 5.35 | 2.15 | +3.20 ± 0.27 | +2.57 to +3.83 | < 0.001 | 8 of 8 |
| orientation SD (degrees), small steps: trained − control | 2.55 | 1.23 | +1.32 ± 0.12 | +1.03 to +1.61 | < 0.001 | 8 of 8 |
| spacing SD (%), large steps: trained − control | 10.49 | 6.41 | +4.08 ± 0.31 | +3.35 to +4.81 | < 0.001 | 8 of 8 |
| orientation SD (degrees), large steps: trained − control | 5.88 | 3.61 | +2.27 ± 0.25 | +1.69 to +2.85 | < 0.001 | 8 of 8 |
| score, small steps: trained − control (named) | 52.7 | 32.6 | +20.1 ± 4.7 | +8.9 to +31.3 | 0.004 | 7 of 8 |
| score, large steps: trained − control (named) | 71.4 | 43.4 | +28.1 ± 4.2 | +18.2 to +37.9 | < 0.001 | 8 of 8 |
| score: trained with small steps − control with large steps | 52.7 | 43.4 | +9.3 ± 2.8 | +2.8 to +15.8 | 0.012 | 7 of 8 |
| score: trained, large − small steps | 71.4 | 52.7 | +18.7 ± 4.8 | +7.4 to +30.1 | 0.006 | 8 of 8 |
| score: control, large − small steps | 43.4 | 32.6 | +10.8 ± 3.1 | +3.5 to +18.1 | 0.010 | 7 of 8 |
| score: small steps, random direction − grid only | 32.6 | 34.9 | −2.3 ± 1.9 | −6.8 to +2.1 | 0.26 | 3 of 8 |
| score: small steps, trained − grid only | 52.7 | 34.9 | +17.8 ± 4.3 | +7.5 to +28.0 | 0.005 | 8 of 8 |
| score: large steps, random direction − grid only | 43.4 | 34.9 | +8.5 ± 2.5 | +2.6 to +14.3 | 0.011 | 7 of 8 |
| score: large steps, trained − grid only | 71.4 | 34.9 | +36.5 ± 3.0 | +29.5 to +43.6 | < 0.001 | 8 of 8 |
| score: small steps, random direction − spacing and orientation spread | 32.6 | 53.6 | −21.0 ± 3.5 | −29.3 to −12.7 | < 0.001 | 0 of 8 |
| score: small steps, trained − spacing and orientation spread | 52.7 | 53.6 | −0.9 ± 4.1 | −10.5 to +8.7 | 0.83 | 3 of 8 |
| score: large steps, random direction − spacing and orientation spread | 43.4 | 53.6 | −10.2 ± 3.0 | −17.3 to −3.2 | 0.011 | 1 of 8 |
| score: large steps, trained − spacing and orientation spread | 71.4 | 53.6 | +17.9 ± 3.6 | +9.3 to +26.4 | 0.002 | 8 of 8 |
| score: small steps, random direction − spread × 3 | 32.6 | 78.5 | −45.9 ± 2.5 | −51.7 to −40.1 | < 0.001 | 0 of 8 |
| score: small steps, trained − spread × 3 | 52.7 | 78.5 | −25.8 ± 4.6 | −36.6 to −14.9 | < 0.001 | 0 of 8 |
| score: large steps, random direction − spread × 3 | 43.4 | 78.5 | −35.1 ± 4.2 | −45.0 to −25.2 | < 0.001 | 0 of 8 |
| score: large steps, trained − spread × 3 | 71.4 | 78.5 | −7.0 ± 3.6 | −15.5 to +1.5 | 0.092 | 3 of 8 |

**Reading, by the rules fixed in the plan.** Every number is an estimate with its 95 % interval. None is a planned test.

- **Spread against the control.** Both trained codes end with more spread than their controls, in spacing and in orientation. All four multiples lie above 1.2 with their whole interval, so noise does not explain them. This shows that the reward signal moves single cells in a direction that lasts. Any trainable number per cell does that: the per-cell look-aheads also spread about twice as far as their control. It does not show that spread is useful.
- **Still rising.** Over the last 100 M frames the spread beyond chance grew with small steps, in spacing and in orientation, and with large steps in spacing (last two rows of the table of the trained spread against its control). For the orientation with large steps the rise is not clear (+0.18°, 95 % CI −0.07 to +0.44). Without the correction for chance the spread grew over these frames in all 8 agents of every arm (`data/learned_lattice.csv`). The spread at 600 M frames is therefore set by the step size and the length of training. The recorded values (6 % and 1°) are shown for scale, and no agreement with recordings is claimed.
- **Three times the steps.** The controls reach 2.98 and 2.93 times the spread with three times the steps, as noise must. The trained codes reach 2.00 times in spacing and 2.33 times in orientation, and their part beyond chance 1.62 and 1.96 times. So the trained spread grows less than in proportion to the step size. With large steps 0.10 % of the trained cells sit at the ± 50 % limit, and no cell of the other arms does. That is far below the 2 % from which the plan reads a spread as a lower bound.
- **Per module.** On average over the agents, the spread of the trained codes grows with the spacing of the module. In the controls it is the same in all four. Scaling and turning move a field in proportion to its distance from the centre of the room, and phases are fixed. Training can therefore use the two numbers to move the fields near the walls. That is counted as spread here.
- **Balance.** Beyond chance, the spread with large steps is balanced between spacing and orientation: 1.08 (0.92 to 1.23), where chance gives 1. With small steps it leans towards spacing: 1.31 (1.08 to 1.53). Both are far from the 3.4 of a recorded module.
- **Score against the control (the two named comparisons).** Both trained codes are above their controls: +20.1 ± 4.7 points with small steps (95 % CI +8.9 to +31.3, ahead in 7 of 8 agents) and +28.1 ± 4.2 with large steps (95 % CI +18.2 to +37.9, 8 of 8). The intervals (± 11.2 and ± 9.8 points) are wider than the ± 8 the plan allowed for. Agents take off at different times. In the learning curves both gaps grew over the last 100 M frames: they are about +10 and +20 points at 500 M frames (`data/trained_course.csv`, `data/curves.csv`, Figure 11 of the short page). The scores and the spread at every 100 M frames are in [RESULTS.md](RESULTS.md), and [the page of this part](../trainable_grid/README.md) tells how the runs unfolded.
- **Score against the regular grid.** Both trained codes are above it: +17.8 ± 4.3 with small steps (95 % CI +7.5 to +28.0) and +36.5 ± 3.0 with large steps (95 % CI +29.5 to +43.6). The control with large steps is above it as well: +8.5 ± 2.5 (95 % CI +2.6 to +14.3). By the rule of the plan that part of the gain is credited to spread of any kind. The control with small steps does not differ clearly from the regular grid: −2.3 ± 1.9 (95 % CI −6.8 to +2.1).
- **Amount of spread or place of each cell.** A trained code has more spread than its own control, so trained minus control mixes how much spread there is with where each cell went. Where each cell went can count only where a control has at least as much spread. That is small steps trained (6.97 cm for a field 1 m from the centre) against large steps in random directions (8.99 cm). By this combined measure the control had the larger spread in every pair of agents throughout the run (`data/learned_lattice.csv`). In spacing alone one trained agent passed its control after about 495 M frames (6.73 against 6.47 % at the end). In the 115 cm module the trained code ends with about as much as the control (6.86 against 6.34 % and 3.55 against 3.49° on average). The trained code scores higher all the same: +9.3 ± 2.8 points (95 % CI +2.8 to +15.8, ahead in 7 of 8 agents). In the learning curves this lead opens late: it is below 1 point until about 470 M frames and about 2 points at 500 M. So training does more than add spread. Whether that is which cell got which change, the changed module spacings (next point), or a code that changes in step with the agent, these runs cannot say.
- **Module means.** With large steps the mean spacing of all four modules grew, by 3.4 to 9.4 % on average over the agents, with the same sign in 8 of 8 agents. With small steps that holds for the 81 and 115 cm modules (+6.1 and +1.8 %). The 40 cm module also grew on average (+0.66 %, 95 % CI +0.03 to +1.29), but 2 of 8 agents went the other way. It counts by its interval and not by its sign in every agent, so we leave it out. In the controls no module mean moved in a common direction. By the rule of the plan the gain of the trained codes over their controls is therefore credited to training the two numbers as a whole, not to spread within a module alone. Whether it comes from which cell got which change, from the larger module spacings, or from a code that changes in step with the agent, these runs cannot say. The modules also turned as a whole (last column of the table of module means). By the plan that is given as a size only, because its direction differs from agent to agent.
- **Against the fixed spread codes.** With large steps the trained code ends above the fixed code with the recorded spread: +17.9 ± 3.6 (95 % CI +9.3 to +26.4). Against the fixed code with three times that spread the difference is not clear: −7.0 ± 3.6 (95 % CI −15.5 to +1.5). With small steps the trained code is within ± 9.6 points of the recorded spread (−0.9 ± 4.1, 95 % CI −10.5 to +8.7) and below three times that (−25.8 ± 4.6, 95 % CI −36.6 to −14.9). The fixed codes have their spread from the first frame and the trained codes build theirs during the run. A lower score therefore does not mean worse spread. In the plot of score against spread (Figure 11 of the short page, bottom right) the trained agents scatter around the line that joins the averages of the fixed codes, with 4 of 8 above it at each step size. Of the 16 control agents, 12 lie below it.
- **Where the gain is.** In the final test of 200 episodes the trained codes score 55.3 (small steps) and 66.5 points (large steps), and their controls 30.8 and 40.0. With the remembered goal code switched off the four arms score 28.8 to 34.5, and trained minus control falls from +24.5 to +3.6 points with small steps and from +26.4 to +2.6 with large steps. So most of the gain needs the remembered goal, as with the fixed spread.
- **Not continued.** The plan allows a continuation only if trained minus control in score is not clear. It is clear at both step sizes, so the runs end at 600 M frames.

![cells](figures/trained_lattice_cells.png)

*Every cell of the final networks, all 8 agents of an arm: change of spacing against change of orientation. Teal: trained. Grey: control. Left: small steps. Right: large steps. The two panels have different scales.*

### LSTM agents in the mix of changed rooms

Training score after 500 M frames, against the grid-only code:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 27.5 ± 0.9 | – | – | – | – | – |
| 20 cm ahead (`u20`) | 8 | 26.4 ± 1.6 | −1.1 ± 1.5 | −4.6 to +2.4 | 0.47 | – | 4 of 8 |
| 10 % of spacing (`prop10`) | 8 | 28.6 ± 2.2 | +1.0 ± 2.0 | −3.8 to +5.8 | 0.63 | – | 5 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 31.1 ± 1.9 | +3.6 ± 2.3 | −1.8 to +9.0 | 0.16 | – | 6 of 8 |

The same against the 20 cm code:

| code | agents | training score ± SEM | difference to 20 cm ahead ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 27.5 ± 0.9 | +1.1 ± 1.5 | −2.4 to +4.6 | 0.47 | – | 4 of 8 |
| 20 cm ahead (`u20`) | 8 | 26.4 ± 1.6 | – | – | – | – | – |
| 10 % of spacing (`prop10`) | 8 | 28.6 ± 2.2 | +2.1 ± 2.2 | −3.0 to +7.3 | 0.36 | – | 4 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 31.1 ± 1.9 | +4.7 ± 2.3 | −0.7 to +10.1 | 0.080 | – | 5 of 8 |

After 250 M frames:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 22.6 ± 1.5 | – | – | – | – | – |
| 20 cm ahead (`u20`) | 8 | 23.2 ± 1.4 | +0.7 ± 1.1 | −1.9 to +3.2 | 0.55 | – | 4 of 8 |
| 10 % of spacing (`prop10`) | 8 | 24.3 ± 2.0 | +1.7 ± 2.3 | −3.6 to +7.1 | 0.47 | – | 3 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 25.4 ± 1.7 | +2.8 ± 1.9 | −1.7 to +7.3 | 0.18 | – | 7 of 8 |

**Spread in the LSTM agents (added, not in the plan).** Spread × 3 and the Ouchi & Fujisawa code with spread, shear and moved fields, 8 agents each, 500 M frames:

| code | agents | training score ± SEM | difference to grid only ± SEM | 95 % CI | p | p (Holm) | agents higher |
|---|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 27.5 ± 0.9 | – | – | – | – | – |
| spread × 3 (`gcvar3`) | 8 | 32.4 ± 2.3 | +4.8 ± 2.7 | −1.5 to +11.2 | 0.12 | – | 6 of 8 |
| 20 cm ahead (`u20`) | 8 | 26.4 ± 1.6 | −1.1 ± 1.5 | −4.6 to +2.4 | 0.47 | – | 4 of 8 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 31.1 ± 1.9 | +3.6 ± 2.3 | −1.8 to +9.0 | 0.16 | – | 6 of 8 |
| Ouchi & Fujisawa + all three (`mecreal`) | 8 | 26.1 ± 1.6 | −1.4 ± 1.3 | −4.5 to +1.6 | 0.30 | – | 4 of 8 |

| comparison | difference ± SEM | 95 % CI | p | p (Holm) | p (sign flip) | agents higher |
|---|---|---|---|---|---|---|
| spread × 3 − grid only | +4.8 ± 2.7 | −1.5 to +11.2 | 0.12 | – | 0.12 | 6 of 8 |
| Ouchi & Fujisawa + all three − Ouchi & Fujisawa (mean 27 %) | −5.0 ± 2.8 | −11.5 to +1.5 | 0.11 | – | 0.12 | 3 of 8 |
| Ouchi & Fujisawa + all three − grid only | −1.4 ± 1.3 | −4.5 to +1.6 | 0.30 | – | 0.29 | 4 of 8 |

**Tests room by room.** The final networks were tested for 200 episodes in each room: the open room, the 21 rooms of the training mix, and 6 room conditions that were never trained.

| | grid only | 20 cm ahead | 10 % of spacing | Ouchi & Fujisawa (mean 27 %) | spread × 3 | Ouchi & Fujisawa + all three | 20 cm ahead − grid only | 10 % of spacing − grid only | Ouchi & Fujisawa (mean 27 %) − grid only | spread × 3 − grid only | Ouchi & Fujisawa + all three − grid only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open room | 34.5 | 37.5 | 36.6 | 42.7 | 42.6 | 37.9 | +3.0 ± 5.0 (p 0.57) | +2.1 ± 3.1 (p 0.52) | +8.2 ± 4.9 (p 0.14) | +8.1 ± 4.7 (p 0.13) | +3.4 ± 3.1 (p 0.31) |
| the 21 training rooms | 28.3 | 28.7 | 27.4 | 31.4 | 33.9 | 28.0 | +0.4 ± 1.2 (p 0.72) | −0.8 ± 2.7 (p 0.76) | +3.1 ± 1.6 (p 0.097) | +5.6 ± 3.2 (p 0.12) | −0.3 ± 2.4 (p 0.91) |
| rooms with a door wall | 25.1 | 26.0 | 23.7 | 29.5 | 30.2 | 25.3 | +0.8 ± 2.0 (p 0.69) | −1.4 ± 2.7 (p 0.62) | +4.4 ± 2.7 (p 0.15) | +5.0 ± 3.5 (p 0.19) | +0.1 ± 3.3 (p 0.98) |
| rooms with an obstacle | 38.9 | 40.1 | 37.7 | 42.5 | 45.9 | 37.6 | +1.2 ± 2.0 (p 0.56) | −1.2 ± 3.5 (p 0.74) | +3.6 ± 2.2 (p 0.14) | +7.1 ± 3.9 (p 0.11) | −1.3 ± 2.6 (p 0.63) |
| rooms with both | 23.0 | 22.3 | 23.6 | 24.7 | 32.3 | 23.2 | −0.7 ± 3.0 (p 0.81) | +0.5 ± 4.3 (p 0.90) | +1.6 ± 2.5 (p 0.55) | +9.3 ± 4.4 (p 0.071) | +0.2 ± 2.9 (p 0.95) |
| rooms with a moving goal | 28.0 | 28.4 | 27.0 | 30.8 | 32.3 | 27.7 | +0.4 ± 1.2 (p 0.75) | −0.9 ± 2.4 (p 0.71) | +2.9 ± 1.3 (p 0.064) | +4.4 ± 2.7 (p 0.15) | −0.3 ± 2.2 (p 0.89) |
| rooms never trained | 20.5 | 21.7 | 22.9 | 24.7 | 26.2 | 22.3 | +1.2 ± 2.4 (p 0.63) | +2.4 ± 2.6 (p 0.37) | +4.2 ± 2.2 (p 0.10) | +5.7 ± 3.7 (p 0.17) | +1.9 ± 2.6 (p 0.50) |

**Lesions in the LSTM agents** (test in the training mix):

| code | agents | test score ± SEM | predictive cells off, beyond 169 random cells off | look-aheads set to zero | whole code off | goal code off |
|---|---|---|---|---|---|---|
| grid only (`gc100`) | 8 | 30.5 ± 1.4 | – | – | −3.4 ± 2.0 | −1.2 ± 0.6 |
| 20 cm ahead (`u20`) | 8 | 29.9 ± 2.0 | −1.5 ± 0.5 | −1.6 ± 0.5 | −4.6 ± 1.3 | −2.0 ± 0.6 |
| 10 % of spacing (`prop10`) | 8 | 28.7 ± 3.4 | −0.2 ± 0.3 | −0.6 ± 0.3 | −4.1 ± 2.2 | −2.0 ± 1.0 |
| Ouchi & Fujisawa (mean 27 %) (`mec`) | 8 | 31.4 ± 1.3 | −2.0 ± 0.6 | −2.0 ± 0.8 | −5.3 ± 2.9 | −1.0 ± 1.0 |

**Trainable look-aheads in the LSTM agents:**

| room | start | agents | 40 cm module | 57 cm module | 81 cm module | 115 cm module |
|---|---|---|---|---|---|---|
| room mixture, LSTM agents | start at 0 cm | 4 | 6.3 ± 4.6 cm (16 %) | 14.4 ± 1.2 cm (25 %) | 19.3 ± 0.7 cm (24 %) | 28.4 ± 2.1 cm (25 %) |
| room mixture, LSTM agents | start at 20 cm | 4 | 20.1 ± 1.9 cm (50 %) | 22.7 ± 1.1 cm (40 %) | 22.2 ± 1.4 cm (28 %) | 31.0 ± 1.4 cm (27 %) |
| room mixture, LSTM agents | control, start at 0 cm | 1 | 0.1 cm | −2.8 cm | 0.1 cm | 1.1 cm |
| room mixture, LSTM agents | control, start at 20 cm | 1 | 18.5 cm | 19.1 cm | 21.8 cm | 23.1 cm |

| room | frames | trainable code | score ± SEM | fixed code | difference ± SEM | 95 % CI | agents higher |
|---|---|---|---|---|---|---|---|
| room mixture, LSTM agents | 500 M | start at 0 cm | 27.3 ± 1.7 | grid only | −1.9 ± 2.0 | −8.3 to +4.5 | 2 of 4 |
| room mixture, LSTM agents | 500 M | start at 0 cm | 27.3 ± 1.7 | 20 cm ahead | −0.6 ± 3.4 | −11.4 to +10.2 | 2 of 4 |
| room mixture, LSTM agents | 500 M | start at 20 cm | 25.7 ± 4.1 | 20 cm ahead | −2.2 ± 6.1 | −21.5 to +17.1 | 2 of 4 |

## Sources

| topic | source | what it says |
|---|---|---|
| look-ahead of predictive grid cells | Ouchi & Fujisawa 2024, *Science* 385:776 | 305 predictive grid cells in six rats, next to 558 phase-precession and 241 phase-locked grid cells. Look-ahead 22.5 ± 10.2 cm (mean ± SD), 0.27 ± 0.11 of the cell's own spacing (quartiles 0.21 / 0.27 / 0.34, range 0.01 to 0.50, read off their Fig. 3G). The look-ahead follows the animal's path, scales with grid spacing and not with time or speed, and is the same in the four directions of travel tested. A sideways part was not measured. The paper gives no share of predictive cells. From its Table S1 it is 305 of 1,104 classified grid cells in the six rats (27.6 %), and 448 of 1,339 (33.5 %) with three further rats of a second experiment. Both shares are our own sums. Per rat the share runs from 16 % to 66 %. |
| the same, lab analysis | Gardner et al. 2022, *Nature* 602:123 (recordings) | 108 predictive grid cells in nine module recordings from three rats. This is an unpublished lab analysis. Gardner et al. themselves report no look-aheads. 87 of the 108 come from one rat whose three modules were recorded on two days, so some cells may be counted twice. Look-ahead mean 8.3 cm, median 6 cm, quartiles 4 and 10 cm, measured in 2 cm steps. Divided by the module spacings read off Gardner's Extended Data Fig. 2 (57 to 126 cm) this is a mean of 0.095 and a median of 0.067 of the spacing. The look-ahead is about the same in centimetres in small and large modules (module medians 5 to 9 cm). |
| the same, mice | Liu et al. 2026, *Advanced Science* | Two-photon imaging in mice. Prospective cells look 12.4 cm ahead at 56 cm spacing (0.22). They also report cells that look behind. |
| theta sweeps | Vollan et al. 2025, *Nature* 639:995 | Within each theta cycle the position decoded from a grid module sweeps forward by 19.7 ± 0.5 % of the module spacing (mean ± SEM over 31 modules, r = 0.95 between sweep length and spacing), alternating about 20° to the left and right of the head direction (19.3 ± 3.5°, mean ± SEM). |
| several look-ahead times at once | Jensen et al. 2026, *eLife* 15:RP109757; El-Gaby et al. 2024, *Nature* 636:671 | The model the PI mentioned. Jensen et al. is a model of prefrontal cortex in which different groups of neurons represent different steps into the future at the same time. El-Gaby et al. recorded such neurons in the frontal cortex of mice. Both count the future in steps of a task, not in centimetres. Jensen et al. contrast their model with grid cells, which they describe as coding one place at a time. |
| spread within a module | Redman et al. 2025, *eLife* 13:RP100652 | In the longest recorded module (R12, spacing 85 cm) cells differ in spacing by more than measurement noise explains. Two halves of one cell's recording differ by 1.9 cm and 1.2°, two different cells by 6.9 cm and 2.0°. Their model of that module uses a spacing SD of 5 cm (6 %) and an orientation SD of 1°. Over all eight modules the gap is smaller: 1.7 cm and 1.4° within a cell against 3.6 cm and 1.9° between cells. In the model the spread improves decoding of position from one module. With two neighbouring modules the error is already near zero and the spread does not change it much. With two modules that are not neighbours (spacing ratio 2) the spread helps again. |
| ellipticity and shear | Stensola et al. 2012, *Nature* 492:72; Stensola et al. 2015, *Nature* 518:207 | Mean ellipticity 1.16 (968 cells), shared by the cells of a module. Grid axes sit 7.5° off the walls. Stensola et al. 2015 report that the shear needed to turn a grid by 7.5° (tan 7.5° = 0.13) also gives an ellipticity of 1.16 in their simulated grids, close to the 1.17 they measured. For the same shear our code gives 1.14. We read the abstract, the figure legends and the extended data of the 2015 paper, not its main text. |
| moved fields | Krupic et al. 2018, *Science* 359:1143; Hägglund et al. 2019, *Curr Biol* 29:1047 | Krupic et al. use 5.7 cm as the field shift expected by chance between repeated trials in the same box. In a large box the spacing is about 5 % larger in the centre than along the walls (Hägglund). None of the papers we read gives a number for how far single fields sit off their lattice, so the 6 % used here is our own choice. |
| trainable spatial codes | Kumar et al. 2025, ICML; Banino et al. 2018, *Nature* 557:429 | Kumar et al. train place fields with the reward signal. Fields crowd at the reward and at the start, and stretch backward along the path. In Banino et al. the grid network learned alongside the agent, but with its own supervised loss. No reward gradient reached it. Among the papers we read, none trains the look-ahead of a grid code with a reward signal. We did not search systematically. |

## Caveats

- **The agent.** Most of these tests use the code-only agent, not the LSTM agents of the room-change study. The code is its only source of position, so a change to the code shows most clearly. The plan also expected it to be far less noisy. In these runs it is not: the SD of a paired difference is 4.9 to 6.1 points for the code-only agent at 600 M frames (planned comparisons) and 4.2 to 6.5 for the LSTM agents at 500 M. What holds for the code-only agent need not hold for an agent that sees and remembers.
- **Spread.** The recorded amount is the width Redman et al. used to model their longest recorded module (R12). Over all eight modules cells differ about half as much. Three times that width is beyond anything recorded. The planned test of spread is the one at 300 M frames. The scores at 600 M come from a continuation that was decided after a first look. No learning curve has levelled off at 600 M, so the scores do not show whether spread gives a better agent in the end or a faster one. The single module without spread stays at the score of an agent that only searches, so the gain of +60 points with one module is measured from that floor.
- **One door room.** One layout for all agents. A different layout could give a different answer.
- **Look-ahead and walls.** The look-ahead point is the position plus the shift along the direction of travel. It is not stopped by walls. With a 20 cm look-ahead the point is a place the agent itself can never be (outside the room, inside a wall, or closer than 8 cm to one) for about 11 % of positions and directions in the open room and 21 % in the door room. With a 4 cm look-ahead this is 2 % and 4 %.
- **Goal size.** The remembered goal code is taken where the agent enters the goal zone, a circle of 30 cm radius. A look-ahead of about that length marks a point near the goal's centre. The useful look-ahead is therefore tied to the size of the goal.
- **Size of the field moves.** The 6 % by which fields are moved is our own choice, not a measured value.
- **Recorded look-aheads.** The two sources differ by a factor of about three. They use different animals, tasks and criteria. Both analyses leave out cells that still show a clear grid pattern at zero shift. In Ouchi & Fujisawa the rule is stricter, which probably thins out small look-aheads. That is our reading of their criteria, not a statement in the paper. In the lab analysis the smallest step is 2 cm and a fifth of the cells sit on it.
- **Trainable look-aheads.** Each look-ahead moves by at most 1 mm per update. In the control runs chance alone moved a look-ahead by up to 3.1 cm over a whole run. Differences of a few centimetres between agents or starts are therefore noise. Most look-aheads were still moving when training stopped, so the end values are not where training would settle.
- **Trainable spacing and orientation.** These runs are exploratory and have no planned test. The spread and the score gaps were still growing when training stopped, so the end values depend on the step size and on the length of training. The control redraws the direction of every step. Real noise carries over from one update to the next, which is why a trained spread counts only if its ratio to the control, with its whole 95 % interval, lies above 1.2. A cell's map is scaled and turned about the centre of the room and its phase is fixed, so the two numbers move fields near the walls further than fields in the centre. Such moves are counted as spread here. Trained minus control mixes the amount of spread with where each cell went. The mean spacing of the modules changed as well, so by the plan the gain is credited to training the two numbers as a whole, not to spread alone. The trained code also changes together with the agent, which a fixed code does not. The direct test was not run: fresh agents on the final code, against the same code with each cell's two numbers shuffled among the cells of its module. The door room, the LSTM agents, trainable phases and a start from a spread code were not run either.
- **Runs added later.** The continuation to 600 M frames and the two codes added in the door room and the LSTM agents were decided after early looks at the scores. They are not planned tests.
- **Tests run again.** A spot machine can be switched off while it writes a test result, which leaves an empty file. 3 of the 200-episode lesion tests were lost this way and were run again from the saved final network, with the same test on a different GPU (`data/refilled_tests.json`). No training score is affected.
- **Cost.** About USD 501 of cloud compute at list prices, of USD 600 allowed: USD 327 for the planned runs, USD 162 for the runs added later, and about USD 12 for tests, the controller and data transfer. Spot L4 GPUs, counted by the fleet watcher.

## Files

| what | where |
|---|---|
| plan fixed before the runs | `PLAN.md` |
| all tables | `RESULTS.md` |
| numbers of the write-up | `summary.json`, `data/door_eval_summary.json`, `data/lstm_rooms_summary.json` |
| score of every run at every mark | `data/scores.csv` |
| learning curves in 10 M-frame bins | `data/curves.csv` |
| final tests and lesions | `data/final_tests.csv` |
| trainable look-aheads over training | `data/learned_lookaheads.csv` |
| look-aheads learned per cell | `data/free_lookaheads.json` |
| trainable spacing and orientation over training | `data/learned_lattice.csv` |
| scores and spread of these runs at every 100 M frames | `data/trained_course.csv` |
| spacing and orientation change of every cell at the end | `data/learned_lattice_cells.json` |
| training with trainable spacing and orientation | `code/train.py --learn_lattice 1 --lattice_lr <rate>` (control: add `--lattice_scramble 1`) |
| door-room trips that need the door and trips that do not | `data/door_eval.json` |
| LSTM agents tested room by room | `data/lstm_rooms.csv` |
| codes | `code/codes_var.py`, `code/codes_data.py` (recorded look-aheads), `scripts/codes/matrix.py` (run list) |
| training with trainable look-aheads | `code/train.py --learn_shift` |
| analysis, figures, this page | `scripts/codes/analyse.py`, `door_eval.py`, `extras.py`, `figures.py`, `render_readme.py` |
| tests run again after a machine stopped | `scripts/codes/fill_tests.py`, `data/refilled_tests.json` |
| properties of the codes themselves | `scripts/codes/code_stats.py`, `data/code_stats.json` |
| cloud runs | `scripts/codes/fleet.py`, `scripts/codes/launch.py` |

To train one agent: `python -m code.train --cond pgc33 --pgc_shift_rule spacing --pgc_shift_frac 0.10 --seed 1 --policy ff --vision heading_only --encoder_norm layernorm --lr 3e-4 --rms_eps 1e-5 --rooms DO1 --frames 600000000 --out <dir>` (the 10 % code in the door room). `python scripts/launch_matrix.py --matrix_json <file> --dry_run` prints the command of every run of a block written by `python -m scripts.codes.matrix <block> --out <file>`. The run directories are not in the repository.
