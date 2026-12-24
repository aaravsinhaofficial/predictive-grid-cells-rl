# Plan for the code-variation experiment

Written before any of these runs was started (2026-11-27). It fixes what is compared, how, and for how long, so the write-up cannot pick results after the fact.

**Question.** Each follow-up from the 22 November meeting changes one property of the spatial code. Does the change make the code better to navigate with?

**Agents.** Unless stated, the code-only agent: a feed-forward policy whose image shows only its heading, so the code is its only source of position. Eight seeds per code. All codes of a seed share the same cells, so every comparison is paired within seed. Code names are defined in `scripts/codes/matrix.py`.

**Rooms.** The original open room, and a room with a wall, one door and an obstacle (layout DO1 for every seed). The agent cannot see the walls. It has to learn the room from the code.

**Outcome.** The training score (10 points per goal) averaged over the last 25 million frames of training. The 200-episode test of the final network is shown beside it. Earlier runs showed that the test is noisier (SD of a paired difference 4.7 against 3.1).

**Tests.** Paired t-test over the 8 seeds, Holm-corrected within each list of named comparisons below. The exact sign-flip p is given uncorrected as a check. No seed is left out. Training lengths are fixed here. Anything not named below is reported as a difference with a 95 % confidence interval and called descriptive. "No difference" is always written as "within ± X points".

## Open room

Core codes run for 600 M frames, with a readout at 300 M on the way: `gc100`, `u20`, `prop10`, `prop27`, `mec`, `gard`, `rand`, `side`.

Named comparisons at 600 M (4 tests):

1. `prop10` − `u20`: one look-ahead per module at 10 % of its spacing, against 20 cm everywhere.
2. `mec` − `u20`: the Ouchi & Fujisawa shift distribution.
3. `gard` − `u20`: the shifts recorded in the lab's own reanalysis.
4. `side` − `u20`: the same shift pointing sideways.

Named in advance, descriptive: many distances against one, as the mean of `rand` − `u20`, `mec` − `prop27` and `gard` − `prop10`. Also `prop27` − `u20`, `prop27` − `rand`, and every code against `gc100`.

Screen codes run for 300 M frames: `two`, `lr30`, `p100`, `gcvar`, `gcvar3`, `gcshear`, `gcjit`, `mecreal`, `m1`, `m1var`.

Named comparisons at 300 M (4 tests): `gcvar` − `gc100`, `gcshear` − `gc100`, `gcjit` − `gc100`, `mecreal` − `mec`. Descriptive: `gcvar3`, `two`, `lr30`, `p100`, and `m1var` − `m1` (one module, the case in which Redman et al. 2025 predict that variability helps. With four modules they predict little effect.)

## Door room

`gc100`, `u20`, `prop10`, `mec`, `gard`, `rand` for 600 M frames. No code (`none`) for 3 seeds and 300 M frames as the floor.

Check at 100 M frames: the room counts as learnable from the code only if `gc100` is above `none`. If it is not, the door-room runs stop and the write-up says so.

Named comparisons at 600 M (3 tests): `u20` − `gc100`, `prop10` − `u20`, `mec` − `u20`. Descriptive: `rand` − `u20`, `gard` − `u20`, and whether `prop10` − `u20` differs between the two rooms.

## Trainable look-ahead (exploratory, no test)

One forward look-ahead per module, shared by that module's predictive cells and trained together with the policy. Two starts, 0 cm and 20 cm. Open room and door room, 4 seeds each, 600 M frames. Reported: the four look-aheads in centimetres and as a fraction of spacing, and whether the two starts end at the same values. Control: the same runs with the sign of the look-ahead gradient scrambled, which shows how far noise alone moves them.

## The paper's agent (LSTM with first-person vision)

Trained from scratch on the mixture of 21 changed rooms for 500 M frames, 8 seeds: `gc100`, `u20`, `prop10`, `mec`. One outcome: the training score over the last 50 M frames. `u20` − `gc100`, `prop10` − `u20` and `mec` − `u20` are reported as estimates with 95 % confidence intervals, not as tests. Earlier from-scratch runs in changed rooms showed no gap between the grid and the predictive code at 450 M frames, and this agent is about three times noisier than the code-only agent. So this part can only show differences above roughly 12 points.

## What the design can and cannot see

With 8 seeds, the smallest difference found four times out of five is about 3.6 points at 300 M frames and about 5 points at 600 M. The benefit of predictive cells itself is about 3.5 points at 300 M and about 11.5 at 600 M. A code that loses half of that benefit should be visible at 600 M. Differences below about 3 points between codes that all work cannot be resolved.

Two properties of the task matter when reading the results. The look-ahead point is the position plus the shift along the direction of travel, with no check for walls, so it can lie outside the room or behind a wall. And the remembered goal code is taken on the rim of the 30 cm goal zone, which ties the useful look-ahead to that size.

## Added after the launch

Added on 27 November, about an hour after the runs above had started and before any result was looked at.

**Trainable look-ahead in the paper's agent (exploratory, no test).** The same four trainable look-aheads, one per module, in the LSTM agent with first-person vision, trained from scratch on the mixture of 21 changed rooms for 500 M frames. Two starts (0 cm and 20 cm), 4 seeds each, plus one control run per start with the gradient sign scrambled. Reported as for the code-only agent. The spread of the control runs is the yardstick for what counts as movement. If the two starts do not end at the same values, that is reported as not resolved, not as evidence for two optima.

**Reading of all trainable runs.** Each look-ahead moves by at most 1 mm per update. Over 600 M frames noise alone moves it by about 2 cm. Differences of a few centimetres between runs or starts are therefore noise.

## Added on 28 November, after the first write-up

Added after the results above had been written up and published, and before any of the runs below was started. The fixed codes pointed to the spread of spacing and orientation within a module as the property worth training. This part trains it.

**Trainable spacing and orientation (exploratory).** Block `tg`. The code starts as the regular grid (`gc100`). Every cell has two numbers that are trained together with the policy, both starting at zero: the change of its spacing, as a fraction of the module spacing (kept within ± 50 %), and the change of its orientation. The cell's whole map is scaled and turned about the centre of the room. The fixed spread codes `gcvar` and `gcvar3` are members of this family, with the same phases. Phases are not trained. Same optimizer and same mechanism as the trainable look-aheads. Open room, code-only agent, 600 M frames, seeds 1 to 8.

Two step sizes, because the step size sets how far a number can move in a run: learning rate 1e-4 (`lgrid`, the value used for the look-aheads) and 3e-4 (`lgrid3`, the policy's own learning rate). Spacing and orientation use the same learning rate. In these units one step moves a firing field by the same distance whichever of the two changes. Both step sizes are reported in full. Neither is picked afterwards as the result.

Control for each step size: the same eight runs with the sign of the gradient of every number scrambled at every update (`lgridX`, `lgrid3X`). The control takes steps of the same size with no direction that lasts. It is a code with slowly growing random spread, not a code without spread. By this noise alone the spread within a module should reach about 1.5 to 2.2 % of the spacing and 0.9 to 1.2 degrees after 600 M frames with the small steps, and three times that with the large ones. (The upper value assumes one full step per update. A short trial took steps of about two thirds of that.) The mean of a module should move by about 0.2 % and 0.1 degrees with the small steps and three times that with the large ones.

Reported, all as estimates with 95 % confidence intervals. None is a planned test.

1. Spread within a module (SD over the 128 cells of a module, for each module and as the mean of the four): spacing in % of the module spacing, orientation in degrees. Trained against its control as a ratio and as a difference, and whether the part beyond the control is still rising over the last 100 M frames. (The control's own spread never stops rising.) Whether three times larger steps give three times the spread.
2. The balance of the spread beyond chance between spacing and orientation, in units of field displacement. Chance gives 1. A recorded module (6 % and 1 degree) has 3.4.
3. Score at 600 M frames, paired within seed: trained minus control at each step size (the two named comparisons). Also each arm minus `gc100`, and the score of every agent against the spread it reached, with `gc100`, `gcvar` and `gcvar3` as reference points. The 300 M readout is shown in the curves only. With 8 seeds the 95 % interval of a score difference at 600 M is about ± 4 to 5 points, so trained minus control can show a difference of about 6 points or more.
4. The mean spacing and orientation change of each module, against the range of the control.

Reading rules, fixed now.

- More spread than the control means that the reward signal moves single cells in a lasting direction. Any trainable number per cell does that: the per-cell look-aheads spread 1.5 to 2.2 times as far as their control, sideways as much as forward. It does not show that spread is useful.
- Spread and score are each read three ways: above the control, below it, or within its range, written as ± X.
- Whether trained spread is useful is read from the score. A gain over `gc100` that the control shares is credited to spread of any kind. Trained above its own control shows that the training signal helps. But the trained code also has more spread than its control, so this mixes how much spread there is with where each cell went. Where each cell went can only count where a control has at least as much spread. That is the trained code with small steps against the control with large steps.
- The trained code builds its spread during the run. The fixed codes have it from the first frame. A lower score than `gcvar` or `gcvar3` therefore does not mean worse spread.
- The recorded values (6 % and 1 degree) are shown for scale. The spread reached depends on step size and training length, so no agreement with recordings is claimed unless the curves have levelled off.
- If the module means move outside the control's range, the score is credited to trainable spacing and orientation, not to spread.
- Scaling and turning act in proportion to the distance from the centre of the room, and phases are fixed. Training can therefore use these two numbers to move the fields near the walls. That would be counted as spread here.

**If the spread is still growing.** 600 M frames is the planned readout. If the trained spread beyond the control still grows over the last 100 M frames and trained minus control in score is not clear, the runs may be continued from their saved states. That would be reported as an extension, not as the planned result.

Not run, to keep this small: a start from a spread code, the door room, the LSTM agents, trainable phases, and a fresh agent trained on the final code against the same values shuffled among the cells of each module. The last one is the direct test of whether the arrangement that training finds is better than a random one of the same size. It is the next step if the scores here point that way.

**Added after the launch of block `tg`.** Written on 28 November, about an hour after these runs had started and before any score, or any spread beyond the first few minutes of training, had been looked at. Two reviews of the control measured the noise of the gradient on networks that were held fixed, so that every change from one update to the next is noise. Three reading rules follow. The second replaces "against the range of the control" in readout 4 and in the rule on module means above.

- The control redraws the sign of every number at every update. Real noise is less clean. It carries over from one update to the next within an episode, which lasts 14 updates. With no lasting direction at all it therefore spreads a number further than the control does: by about 3 % in one measurement and by about 15 % in the other. Trained spread counts as above the control only if the ratio, with its interval, lies above 1.2. Spread beyond chance is computed against 1.3 times the variance of the control, which is the larger of the two estimates.
- Real noise is shared between the cells of a module, and the noise of the control is not. Noise alone therefore moves the mean of a module about two to four times as far in a trained run as in the control. The control's range is not the yardstick for module means. The mean spacing change of a module counts only if it has the same sign across the 8 agents (mean against zero, with its 95 % interval). Module orientations differ from seed to seed, so the orientation change of a module has no common direction and is reported as a size only.
- The share of cells at the ± 50 % limit is reported beside every spread. If more than about 2 % of an arm's cells sit there, its spread is a lower bound, and "three times the steps, three times the spread" is not read for that arm.

The interval of a score difference may be wider than stated above, up to about ± 8 points, because agents take off at different times.

## Added on 24 December: predictive cells in the one-module code

Written before any of the runs below was started.

**Question.** Spread within a module and predictive cells each raise the score. Do the two gains add up, or does one make the other unnecessary?

**Runs.** Block `mp`. Two new codes, each with 8 agents (seeds 1 to 8), open room, code-only agent, 600 M frames, same training settings as all other blocks.

- `m1p`: the one-module code `m1` (512 cells, spacing 81 cm) with 33 % predictive cells that look 20 cm ahead.
- `m1varp`: the one-module code with recorded spread `m1var` (6 % and 1 degree) with the same predictive cells.

The predictive cells are chosen and shifted as in the code used so far (`u20`). 20 cm is 25 % of the 81 cm spacing. The two codes without predictive cells are the existing runs of `m1` and `m1var` (21.1 and 81.0 points). Those were trained to 300 M frames and then continued to 600 M from their saved states. The new runs train to 600 M without a break.

**Reported.** Training score over the last 25 M frames at 600 M, paired within seed, as estimates with 95 % confidence intervals. No test is planned.

1. `m1p` − `m1`: the gain from predictive cells without spread.
2. `m1varp` − `m1var`: the gain from predictive cells with spread.
3. The difference of the two gains.

The final tests (intact, code off, goal code off) are reported as in the other blocks. Earlier points of the curves are description only.

**Reading rules, fixed now.**

- With 8 agents the 95 % interval of one gain is about ± 4 to 5 points, and of the difference of the two gains about ± 6 to 7.
- If gain 1 is clear and gain 2 is clearly smaller, the two overlap: with spread the predictive cells add less.
- If the two gains are about the same and both clear, they add up.
- If gain 1 is not clear, these runs cannot answer the question, because there is then no gain that spread could replace. For scale: in the four-module code the predictive cells gave + 8.4 ± 1.9 points.
- A smaller gain 2 could also come from a limit of the task or the agent near 80 points. The highest score of any code so far is 81.0, so a ceiling cannot be ruled out. A lower score with predictive cells is reported as such.
- This is one module, one spacing, one look-ahead and one room. Nothing is claimed for the four-module code.
