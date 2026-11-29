# Code variations: details

Methods, every statistic, sources and caveats behind the [short page](README.md). All tables are in [RESULTS.md](RESULTS.md).

The comparisons, the outcome and the training lengths were fixed in [PLAN.md](PLAN.md) before the cloud runs started (commit `799d9932`). The trainable look-ahead in the LSTM agent was added to the plan about an hour after the launch, before any result was looked at (commit `9fd6682e`). The free look-ahead per cell is not in the plan and is exploratory. Six local pilot runs in the door room (one seed, stopped at 20 M frames) and 18 short test runs came before the plan and are not counted.
<!--IF tg_done() or tg_running()-->

The trainable spacing and orientation of 28 November was added to the plan before its launch (commit `6003dcba`). Three of its reading rules were added about an hour after the launch, before any score, or any spread beyond the first few minutes of training, had been looked at (commit `578d578a`): the limit of 1.2 for the ratio to the control together with the factor of 1.3 on the control's variance, module means read by their sign, and the limit of 2 % for cells at ± 50 %. The same commit widened the expected interval of a score difference to about ± 8 points. Two trial runs of 6 M frames came before that part of the plan, and two test runs of 8 M frames at the launch checked that a stopped machine resumes. None is counted.
<!--END-->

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
<!--IF tg_done() or tg_running()-->
| added on 28 November: trainable spacing and orientation | open | code only | 2 step sizes, each with a control | 8 | 600 M |
<!--END-->

257 planned training runs, the 6 exploratory free look-ahead runs and {{64 if (tg_done() or tg_running()) else 32}} added ones{{' (32 after a first look, and the 32 of 28 November)' if (tg_done() or tg_running()) else ''}}. The continued runs are the same 80 runs trained further from the state saved at 300 M frames (network, optimizer and random-number state). Their episodes start afresh at that point, as they do whenever a spot machine is stopped and a run resumes. All but the six "free look-ahead" runs ran on spot L4 GPUs in the cloud.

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

{{t_named('open', 600, ['prop10 - u20', 'mec - u20', 'gard - u20', 'side - u20'])}}

All eight codes against the 20 cm code:

{{t_codes('open', 600, ['gc100', 'u20', 'prop10', 'prop27', 'mec', 'gard', 'rand', 'side'], 'u20')}}

The same against the grid-only code:

{{t_codes('open', 600, ['gc100', 'u20', 'prop10', 'prop27', 'mec', 'gard', 'rand', 'side'], 'gc100')}}

Further comparisons, descriptive and not corrected:

{{t_named('open', 600, ['prop27 - u20', 'rand - u20', 'prop27 - rand', 'mec - prop27', 'gard - prop10', 'u20 - gc100'])}}

**Many distances against one.** Three pairs of codes have about the same mean look-ahead and differ in whether it is one distance per module or many: random against 20 cm, Ouchi & Fujisawa against 27 %, lab recordings against 10 %. Averaged over the three pairs, many minus one is {{d(blk('open', 600)['many_vs_one'])}} points (95 % CI {{ci(blk('open', 600)['many_vs_one'])}}, {{p(blk('open', 600)['many_vs_one'])}}, {{k(blk('open', 600)['many_vs_one'])}} agents higher).

### Open room after 300 M frames (follow-ups 4, 5 and 6)

The four named comparisons, Holm-corrected together:

{{t_named('open', 300, ['gcvar - gc100', 'gcshear - gc100', 'gcjit - gc100', 'mecreal - mec'])}}

All 18 codes against the grid-only code. The eight codes of the 600 M block are read here at 300 M:

{{t_codes('open', 300, ['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'u20', 'prop10', 'prop27', 'mec', 'mecreal', 'gard', 'rand', 'two', 'side', 'lr30', 'p100'], 'gc100')}}

The codes with predictive cells against the 20 cm code:

{{t_codes('open', 300, ['u20', 'prop10', 'prop27', 'mec', 'mecreal', 'gard', 'rand', 'two', 'side', 'lr30', 'p100'], 'u20')}}

Further comparisons, descriptive and not corrected:

{{t_named('open', 300, ['gcvar3 - gc100', 'm1var - m1', 'm1 - gc100', 'two - u20', 'two - rand', 'lr30 - u20', 'p100 - u20', 'prop27 - rand', 'u20 - gc100'])}}

**Is a code with spread simply more active?** No. In all 18 codes a cell has the same mean activity ({{n(CS['gc100']['mean'], 3)}}) and the same variation of activity (SD {{n(CS['gc100']['sd'], 3)}}). The table gives two properties of the codes themselves, computed from 4,500 random places without any agent (`scripts/codes/code_stats.py`, mean of the 8 seeds). Similarity is the correlation of two population vectors. "Distant" means more than 40 cm apart, and the number is the similarity of the most alike 0.1 % of such pairs. The readout is a linear fit of x and y, tested on places it was not fitted on. An error near 100 cm means that position cannot be read out linearly at all.

{{t_stats(['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'u20', 'mec', 'mecreal', 'p100'])}}

Neither orders the scores. Moved fields make position as easy to read out linearly as spread does, and they do not help. One module with spread still mixes up distant places, and it scores highest. Which property of the codes with spread the agent uses is open. What it uses them for is clearer: returning to a goal it has already found (see "Search and return" below).

**Check against the runs of October.** The grid-only and the 20 cm code were trained in October with the same seeds and settings, on other machines. New minus old at 300 M frames: grid only {{d(blk('open', 300)['rerun_check']['gc100'])}} points ({{k(blk('open', 300)['rerun_check']['gc100'])}} agents higher), 20 cm {{d(blk('open', 300)['rerun_check']['u20'])}} ({{k(blk('open', 300)['rerun_check']['u20'])}}). A training run is not bit-reproducible across machines, so this difference is the size of pure rerun noise.

At 600 M frames the two sets are no longer the same procedure. The October runs stopped at 300 M and were then trained on from their weights with a freshly started optimizer. The runs here train to 600 M without a stop. New minus old at 600 M: grid only {{d(blk('open', 600)['rerun_check']['gc100'])}} points ({{k(blk('open', 600)['rerun_check']['gc100'])}} agents higher), 20 cm {{d(blk('open', 600)['rerun_check']['u20'])}} ({{k(blk('open', 600)['rerun_check']['u20'])}}). The 20 cm code therefore leads the grid-only code by {{d(c('open', 600, 'u20 - gc100'))}} points here ({{k(c('open', 600, 'u20 - gc100'))}} agents, {{p(c('open', 600, 'u20 - gc100'))}}) and by {{d(blk('open', 600)['rerun_check']['old_gap'])}} in the runs of October. The two leads differ by {{d(blk('open', 600)['rerun_check']['gap_change'])}} points (95 % CI {{ci(blk('open', 600)['rerun_check']['gap_change'])}}, {{p(blk('open', 600)['rerun_check']['gap_change'])}}, smaller here in {{blk('open', 600)['rerun_check']['gap_change']['n'] - blk('open', 600)['rerun_check']['gap_change']['pos']}} of {{blk('open', 600)['rerun_check']['gap_change']['n']}} agents). The two sets drift apart late: the leads differ by {{d(blk('open', 600)['rerun_check']['gap_change_at']['400'])}} at 400 M and by {{d(blk('open', 600)['rerun_check']['gap_change_at']['500'])}} at 500 M. We did not test what causes the difference. The restart of the optimizer is the one known difference in procedure.

<!--IF has('open', 600, 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'mecreal', 'two', 'lr30', 'p100')-->
### Open room after 600 M frames, all 18 codes (added, not in the plan)

The ten codes of the 300 M block were trained on to 600 M frames. All 18 codes against the grid-only code:

{{t_codes('open', 600, ['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'u20', 'prop10', 'prop27', 'mec', 'mecreal', 'gard', 'rand', 'two', 'side', 'lr30', 'p100'], 'gc100')}}

The codes with predictive cells against the 20 cm code:

{{t_codes('open', 600, ['u20', 'prop10', 'prop27', 'mec', 'mecreal', 'gard', 'rand', 'two', 'side', 'lr30', 'p100'], 'u20')}}

The comparisons of the 300 M block again at 600 M, descriptive and not corrected:

{{t_named('open', 600, ['gcvar - gc100', 'gcvar3 - gc100', 'gcvar3 - gcvar', 'gcshear - gc100', 'gcjit - gc100', 'mecreal - mec', 'm1 - gc100', 'm1var - m1', 'm1var - gc100', 'two - u20', 'two - rand', 'lr30 - u20', 'p100 - u20'])}}

![all lattice codes at 600 M](figures/open_lattice_600.png)

*Open room after 600 million frames, the codes of Figure 7 of the short page. Read it like that figure.*

<!--END-->
### Door room after 600 M frames

The three named comparisons, Holm-corrected together:

{{t_named('door', 600, ['u20 - gc100', 'prop10 - u20', 'mec - u20'])}}

All six codes against the 20 cm code:

{{t_codes('door', 600, ['gc100', 'u20', 'prop10', 'mec', 'gard', 'rand'], 'u20')}}

The same against the grid-only code:

{{t_codes('door', 600, ['gc100', 'u20', 'prop10', 'mec', 'gard', 'rand'], 'gc100')}}

After 300 M frames, with the agents that get no code (3 agents, trained for 300 M frames only):

{{t_codes('door', 300, ['none', 'gc100', 'u20', 'prop10', 'mec', 'gard', 'rand'], 'gc100')}}

![learning curves](figures/curves.png)

*Score during training in the open room and the door room, for the codes of follow-ups 1 and 3. Line: average of the 8 agents. Shaded band: how uncertain that average is. Grey: the agents that get no code (3 agents, 300 M frames).*

**Does the room change which code is better?** The difference 10 % minus 20 cm in the door room, minus the same difference in the open room, agent by agent: {{d(blk('door', 600)['room_interaction'])}} points (95 % CI {{ci(blk('door', 600)['room_interaction'])}}, {{p(blk('door', 600)['room_interaction'])}}).

<!--IF has('door', 600, 'gcvar3', 'mecreal')-->
**Spread in the door room (added, not in the plan).** Spread × 3 and the Ouchi & Fujisawa code with spread, shear and moved fields, 8 agents each, 600 M frames:

{{t_codes('door', 600, ['gc100', 'gcvar3', 'u20', 'mec', 'mecreal'], 'gc100')}}

{{t_named('door', 600, ['gcvar3 - gc100', 'mecreal - mec', 'mecreal - gc100'])}}

<!--END-->
**Trips through the door.** The trained agents were tested for 200 episodes in the door room. Every trip to a goal the agent had already found once was sorted by whether the start and the goal lie on the same side of the wall.

{{t_groups(D, [('score', 'test score'), ('reach_same', 'goal reached, same side (share of trips)'), ('reach_door', 'goal reached, through the door (share of trips)'), ('steps_same', 'steps to the goal, same side'), ('steps_door', 'steps to the goal, through the door'), ('wall_contact', 'share of steps pushing against a wall')], ['gc100', 'u20', 'prop10', 'mec', 'gard', 'rand'], 'u20', 2)}}

### Tests of the final networks and lesions

Each final network was tested for 200 episodes. The lesion columns give the change of the test score when part of the code is switched off at test time. A negative number means the agent got worse.

- **Predictive cells off.** The 169 predictive cells are silenced. The number is the loss beyond that of silencing 169 random cells (mean of three random sets).
- **Look-aheads set to zero.** The predictive cells keep firing but for the agent's own place.
- **Whole code off** and **goal code off** silence the current code or the remembered goal code.

Open room, 600 M frames:

{{t_lesions('open', 600, ['gc100', 'u20', 'prop10', 'prop27', 'mec', 'gard', 'rand', 'side'])}}

Open room, 300 M frames:

{{t_lesions('open', 300, ['gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'mecreal', 'two', 'lr30', 'p100'])}}

<!--IF has('open', 600, 'gcvar3', 'm1var', 'mecreal') and 'gcvar3' in S['open']['final_test'].get('600', {}).get('codes', {})-->
The same codes after 600 M frames (added):

{{t_lesions('open', 600, ['gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'mecreal', 'two', 'lr30', 'p100'])}}

<!--END-->

Door room, 600 M frames:

{{t_lesions('door', 600, ['gc100', 'u20', 'prop10', 'mec', 'gard', 'rand'])}}

**Search and return.** The same tests record two more things: the step at which the agent first reaches the goal in an episode of 1,350 steps (the search), and how many goals per 1,000 steps it reaches after that (the returns). The goal code is zero until the first goal of an episode, so an agent with the goal code switched off is in the state of an agent that is still searching. Open room, 600 M frames:

{{t_search('open', 600, ['gc100', 'gcvar', 'gcvar3', 'gcshear', 'gcjit', 'm1', 'm1var', 'u20', 'prop10', 'prop27', 'mec', 'mecreal', 'gard', 'rand', 'two', 'side', 'lr30', 'p100'])}}

The first goal comes about equally late with every code but the single module without spread. The codes differ in the returns. With the goal code off the returns of those 17 codes lie between {{n(min(sr('open', 600, x, 'returns_no_goal') for x in tested('open', 600) if x != 'm1'))}} and {{n(max(sr('open', 600, x, 'returns_no_goal') for x in tested('open', 600) if x != 'm1'))}} per 1,000 steps, and their scores between {{n(min(without('open', 600, x) for x in tested('open', 600) if x != 'm1'))}} and {{n(max(without('open', 600, x) for x in tested('open', 600) if x != 'm1'))}} points. A small lead remains: spread × 3 is still {{n(without('open', 600, 'gcvar3') - without('open', 600, 'gc100'))}} points and {{n(sr('open', 600, 'gcvar3', 'returns_no_goal') - sr('open', 600, 'gc100', 'returns_no_goal'), 2)}} returns per 1,000 steps ahead of the grid-only code. So most of the gain needs the goal code, and a small part does not. The step of the first goal is too coarse a measure to exclude a small gain in the search. The lesion is a test of trained networks. It shows that the lead of a code needs the goal code. It does not show how the network uses it.

### Trainable look-aheads (follow-up 7)

Look-ahead of each module at the end of training, mean ± SEM over agents, and as a share of the module's spacing. The control runs (one per row) learn from a gradient with scrambled signs.

{{t_learned(['lzero_open', 'lu20_open', 'lzeroX_open', 'lu20X_open', 'lzero_door', 'lu20_door', 'lzeroX_door', 'lu20X_door'])}}

Score of the agents with a trainable code against the agents with a fixed code and the same seeds:

{{t_learned_scores([('open', 600, 'lzero', 'gc100'), ('open', 600, 'lzero', 'u20'), ('open', 600, 'lu20', 'u20'), ('door', 600, 'lzero', 'gc100'), ('door', 600, 'lzero', 'u20'), ('door', 600, 'lu20', 'u20')])}}

**One look-ahead vector per cell (exploratory, not in the plan).** All 512 cells of the grid-only code get their own forward and sideways look-ahead, starting at zero.

{{t_free()}}

<!--IF tg_done()-->
### Trainable spacing and orientation (added on 28 November)

Planned in [PLAN.md](PLAN.md) after the first write-up and before these runs were started. Three of the reading rules were added about an hour after the launch, before any score was looked at. The code starts as the regular grid. Every cell has two trainable numbers that start at zero: the change of its spacing, as a fraction of the module spacing and kept within ± 50 %, and the change of its orientation. The cell's whole map is scaled and turned about the centre of the room, so the fixed spread codes are members of the same family, with the same phases. The two numbers are trained with the policy by the same loss, through the current code and the remembered goal code, with their own learning rate and no gradient clipping. Two step sizes: learning rate 1e-4 ("small steps") and 3e-4 ("large steps", the policy's own learning rate), the same for spacing and orientation. In the control of each step size the sign of every number's gradient is scrambled at every update. It takes steps of the same size in directions that do not last, so it is a code with slowly growing random spread.

Spread within a module at 600 M frames (SD over the 128 cells of a module, mean of the four modules), and the training score. "Both together" is the SD of the distance by which a firing field 1 m from the centre of the room is moved.

{{t_tg()}}

Per module (spacing 40, 57, 81 and 115 cm):

{{t_tg_modules()}}

The trained spread against its control, paired within seed. Every entry is a mean over the agents with its 95 % interval. "Multiple of the control" is the mean of the per-agent ratios. Noise alone gives a trained run a ratio of up to about 1.15, so the spread counts as above the control only if the ratio, with its interval, lies above 1.2. "Spread beyond chance" is √(trained² − 1.3 × control²) per agent, from the mean of the four module SDs, and 0 where that is negative. The balance is its spacing part over its orientation part in units of field displacement: 1 if the two are equal, as chance gives, and 3.4 in a recorded module.

{{t_tg_spread()}}

Three times the steps, three times the spread? Large steps over small steps, mean of the per-agent ratios with its 95 % interval:

{{t_tg_steps3()}}

Mean spacing change of each module: mean over the agents, 95 % interval, and the number of agents with a positive change. It counts only if it has the same sign across the agents. Module orientations differ from seed to seed, so the orientation change of a module is given as a size.

{{t_tg_module_means()}}

All paired comparisons, first minus second within seed. None is a planned test. The two marked "named" are the ones the plan singles out, trained minus control at each step size. They are estimates like the rest, so no correction is applied.

{{t_tg_pairs()}}

**Reading, by the rules fixed in the plan.** Every number is an estimate with its 95 % interval. None is a planned test.

- **Spread against the control.** Both trained codes end with more spread than their controls, in spacing and in orientation. All four multiples lie above 1.2 with their whole interval, so noise does not explain them. This shows that the reward signal moves single cells in a direction that lasts. Any trainable number per cell does that: the per-cell look-aheads also spread about twice as far as their control. It does not show that spread is useful.
- **Still rising.** Over the last 100 M frames the spread beyond chance grew with small steps, in spacing and in orientation, and with large steps in spacing (last two rows of the table of the trained spread against its control). For the orientation with large steps the rise is not clear ({{sg(tg_rise('lgrid3', 'o')['diff'], 2)}}°, 95 % CI {{ci(tg_rise('lgrid3', 'o'), 2)}}). Without the correction for chance the spread grew over these frames in all 8 agents of every arm (`data/learned_lattice.csv`). The spread at 600 M frames is therefore set by the step size and the length of training. The recorded values (6 % and 1°) are shown for scale, and no agreement with recordings is claimed.
- **Three times the steps.** The controls reach {{n(tg_steps3('control', 'lat_s_sd')['mean'], 2)}} and {{n(tg_steps3('control', 'lat_o_sd')['mean'], 2)}} times the spread with three times the steps, as noise must. The trained codes reach {{n(tg_steps3('trained', 'lat_s_sd')['mean'], 2)}} times in spacing and {{n(tg_steps3('trained', 'lat_o_sd')['mean'], 2)}} times in orientation, and their part beyond chance {{n(tg_steps3('trained', 'beyond_s')['mean'], 2)}} and {{n(tg_steps3('trained', 'beyond_o')['mean'], 2)}} times. So the trained spread grows less than in proportion to the step size. With large steps {{n(100 * T['spread']['open']['600']['codes']['lgrid3']['lat_s_clamped']['mean'], 2)}} % of the trained cells sit at the ± 50 % limit, and no cell of the other arms does. That is far below the 2 % from which the plan reads a spread as a lower bound.
- **Per module.** On average over the agents, the spread of the trained codes grows with the spacing of the module. In the controls it is the same in all four. Scaling and turning move a field in proportion to its distance from the centre of the room, and phases are fixed. Training can therefore use the two numbers to move the fields near the walls. That is counted as spread here.
- **Balance.** Beyond chance, the spread with large steps is balanced between spacing and orientation: {{n(tgs('lgrid3', 'excess_spacing_over_orientation')['mean'], 2)}} ({{tg_ci(tgs('lgrid3', 'excess_spacing_over_orientation'))}}), where chance gives 1. With small steps it leans towards spacing: {{n(tgs('lgrid', 'excess_spacing_over_orientation')['mean'], 2)}} ({{tg_ci(tgs('lgrid', 'excess_spacing_over_orientation'))}}). Both are far from the 3.4 of a recorded module.
- **Score against the control (the two named comparisons).** Both trained codes are above their controls: {{d(tgc('lgrid - lgridX'))}} points with small steps (95 % CI {{ci(tgc('lgrid - lgridX'))}}, ahead in {{k(tgc('lgrid - lgridX'))}} agents) and {{d(tgc('lgrid3 - lgrid3X'))}} with large steps (95 % CI {{ci(tgc('lgrid3 - lgrid3X'))}}, {{k(tgc('lgrid3 - lgrid3X'))}}). The intervals ({{within(tgc('lgrid - lgridX'))}} and {{within(tgc('lgrid3 - lgrid3X'))}} points) are wider than the ± 8 the plan allowed for. Agents take off at different times. In the learning curves both gaps grew over the last 100 M frames: they are about +10 and +20 points at 500 M frames (`data/trained_course.csv`, `data/curves.csv`, Figure 11 of the short page). The scores and the spread at every 100 M frames are in [RESULTS.md](RESULTS.md), and [the page of this part](../trainable_grid/README.md) tells how the runs unfolded.
- **Score against the regular grid.** Both trained codes are above it: {{d(tgc('lgrid - gc100'))}} with small steps (95 % CI {{ci(tgc('lgrid - gc100'))}}) and {{d(tgc('lgrid3 - gc100'))}} with large steps (95 % CI {{ci(tgc('lgrid3 - gc100'))}}). The control with large steps is above it as well: {{d(tgc('lgrid3X - gc100'))}} (95 % CI {{ci(tgc('lgrid3X - gc100'))}}). By the rule of the plan that part of the gain is credited to spread of any kind. The control with small steps does not differ clearly from the regular grid: {{d(tgc('lgridX - gc100'))}} (95 % CI {{ci(tgc('lgridX - gc100'))}}).
- **Amount of spread or place of each cell.** A trained code has more spread than its own control, so trained minus control mixes how much spread there is with where each cell went. Where each cell went can count only where a control has at least as much spread. That is small steps trained ({{n(tg('lgrid', 'both'), 2)}} cm for a field 1 m from the centre) against large steps in random directions ({{n(tg('lgrid3X', 'both'), 2)}} cm). By this combined measure the control had the larger spread in every pair of agents throughout the run (`data/learned_lattice.csv`). In spacing alone one trained agent passed its control after about 495 M frames ({{n(T['spread']['open']['600']['codes']['lgrid']['lat_s_sd']['seeds']['7'], 2)}} against {{n(T['spread']['open']['600']['codes']['lgrid3X']['lat_s_sd']['seeds']['7'], 2)}} % at the end). In the 115 cm module the trained code ends with about as much as the control ({{n(T['spread']['open']['600']['codes']['lgrid']['lat_s_sd_m3']['mean'], 2)}} against {{n(T['spread']['open']['600']['codes']['lgrid3X']['lat_s_sd_m3']['mean'], 2)}} % and {{n(T['spread']['open']['600']['codes']['lgrid']['lat_o_sd_m3']['mean'], 2)}} against {{n(T['spread']['open']['600']['codes']['lgrid3X']['lat_o_sd_m3']['mean'], 2)}}° on average). The trained code scores higher all the same: {{d(tgc('lgrid - lgrid3X'))}} points (95 % CI {{ci(tgc('lgrid - lgrid3X'))}}, ahead in {{k(tgc('lgrid - lgrid3X'))}} agents). In the learning curves this lead opens late: it is below 1 point until about 470 M frames and about 2 points at 500 M. So training does more than add spread. Whether that is which cell got which change, the changed module spacings (next point), or a code that changes in step with the agent, these runs cannot say.
- **Module means.** With large steps the mean spacing of all four modules grew, by {{n(min(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} to {{n(max(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} % on average over the agents, with the same sign in 8 of 8 agents. With small steps that holds for the 81 and 115 cm modules ({{sg(T['spread']['open']['600']['module_means']['lgrid']['s'][2]['diff'])}} and {{sg(T['spread']['open']['600']['module_means']['lgrid']['s'][3]['diff'])}} %). The 40 cm module also grew on average ({{sg(T['spread']['open']['600']['module_means']['lgrid']['s'][0]['diff'], 2)}} %, 95 % CI {{ci(T['spread']['open']['600']['module_means']['lgrid']['s'][0], 2)}}), but {{T['spread']['open']['600']['module_means']['lgrid']['s'][0]['n'] - T['spread']['open']['600']['module_means']['lgrid']['s'][0]['pos']}} of 8 agents went the other way. It counts by its interval and not by its sign in every agent, so we leave it out. In the controls no module mean moved in a common direction. By the rule of the plan the gain of the trained codes over their controls is therefore credited to training the two numbers as a whole, not to spread within a module alone. Whether it comes from which cell got which change, from the larger module spacings, or from a code that changes in step with the agent, these runs cannot say. The modules also turned as a whole (last column of the table of module means). By the plan that is given as a size only, because its direction differs from agent to agent.
- **Against the fixed spread codes.** With large steps the trained code ends above the fixed code with the recorded spread: {{d(tgc('lgrid3 - gcvar'))}} (95 % CI {{ci(tgc('lgrid3 - gcvar'))}}). Against the fixed code with three times that spread the difference is not clear: {{d(tgc('lgrid3 - gcvar3'))}} (95 % CI {{ci(tgc('lgrid3 - gcvar3'))}}). With small steps the trained code is within {{within(tgc('lgrid - gcvar'))}} points of the recorded spread ({{d(tgc('lgrid - gcvar'))}}, 95 % CI {{ci(tgc('lgrid - gcvar'))}}) and below three times that ({{d(tgc('lgrid - gcvar3'))}}, 95 % CI {{ci(tgc('lgrid - gcvar3'))}}). The fixed codes have their spread from the first frame and the trained codes build theirs during the run. A lower score therefore does not mean worse spread. In the plot of score against spread (Figure 11 of the short page, bottom right) the trained agents scatter around the line that joins the averages of the fixed codes, with 4 of 8 above it at each step size. Of the 16 control agents, 12 lie below it.
- **Where the gain is.** In the final test of 200 episodes the trained codes score {{n(T['final_test']['open']['lgrid']['intact']['mean'])}} (small steps) and {{n(T['final_test']['open']['lgrid3']['intact']['mean'])}} points (large steps), and their controls {{n(T['final_test']['open']['lgridX']['intact']['mean'])}} and {{n(T['final_test']['open']['lgrid3X']['intact']['mean'])}}. With the remembered goal code switched off the four arms score {{n(min(T['final_test']['open'][x]['no_goal']['mean'] for x in ['lgrid', 'lgrid3', 'lgridX', 'lgrid3X']))}} to {{n(max(T['final_test']['open'][x]['no_goal']['mean'] for x in ['lgrid', 'lgrid3', 'lgridX', 'lgrid3X']))}}, and trained minus control falls from {{sg(T['final_test']['open']['lgrid']['intact']['mean'] - T['final_test']['open']['lgridX']['intact']['mean'])}} to {{sg(T['final_test']['open']['lgrid']['no_goal']['mean'] - T['final_test']['open']['lgridX']['no_goal']['mean'])}} points with small steps and from {{sg(T['final_test']['open']['lgrid3']['intact']['mean'] - T['final_test']['open']['lgrid3X']['intact']['mean'])}} to {{sg(T['final_test']['open']['lgrid3']['no_goal']['mean'] - T['final_test']['open']['lgrid3X']['no_goal']['mean'])}} with large steps. So most of the gain needs the remembered goal, as with the fixed spread.
- **Not continued.** The plan allows a continuation only if trained minus control in score is not clear. It is clear at both step sizes, so the runs end at 600 M frames.

![cells](figures/trained_lattice_cells.png)

*Every cell of the final networks, {{lc_agents()}}: change of spacing against change of orientation. Teal: trained. Grey: control. Left: small steps. Right: large steps. The two panels have different scales.*

<!--END-->
### LSTM agents in the mix of changed rooms

Training score after 500 M frames, against the grid-only code:

{{t_codes('lstm', 500, ['gc100', 'u20', 'prop10', 'mec'], 'gc100')}}

The same against the 20 cm code:

{{t_codes('lstm', 500, ['gc100', 'u20', 'prop10', 'mec'], 'u20')}}

After 250 M frames:

{{t_codes('lstm', 250, ['gc100', 'u20', 'prop10', 'mec'], 'gc100')}}

<!--IF has('lstm', 500, 'gcvar3', 'mecreal')-->
**Spread in the LSTM agents (added, not in the plan).** Spread × 3 and the Ouchi & Fujisawa code with spread, shear and moved fields, 8 agents each, 500 M frames:

{{t_codes('lstm', 500, ['gc100', 'gcvar3', 'u20', 'mec', 'mecreal'], 'gc100')}}

{{t_named('lstm', 500, ['gcvar3 - gc100', 'mecreal - mec', 'mecreal - gc100'])}}

<!--END-->
**Tests room by room.** The final networks were tested for 200 episodes in each room: the open room, the 21 rooms of the training mix, and 6 room conditions that were never trained.

{{t_groups(L, [('open', 'open room'), ('trained', 'the 21 training rooms'), ('door', 'rooms with a door wall'), ('obstacle', 'rooms with an obstacle'), ('both', 'rooms with both'), ('goal_moved', 'rooms with a moving goal'), ('new', 'rooms never trained')], ['gc100', 'u20', 'prop10', 'mec'] + [x for x in ['gcvar3', 'mecreal'] if L['open']['codes'].get(x, {}).get('n', 0) >= 8], 'gc100')}}

**Lesions in the LSTM agents** (test in the training mix):

{{t_lesions('lstm', 500, ['gc100', 'u20', 'prop10', 'mec'])}}

**Trainable look-aheads in the LSTM agents:**

{{t_learned(['lzero_mix', 'lu20_mix', 'lzeroX_mix', 'lu20X_mix'])}}

{{t_learned_scores([('mix', 500, 'lzero', 'gc100'), ('mix', 500, 'lzero', 'u20'), ('mix', 500, 'lu20', 'u20')])}}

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

- **The agent.** Most of these tests use the code-only agent, not the LSTM agents of the room-change study. The code is its only source of position, so a change to the code shows most clearly. The plan also expected it to be far less noisy. In these runs it is not: the SD of a paired difference is {{n(min(t['sd'] for t in blk('open', 600)['named']))}} to {{n(max(t['sd'] for t in blk('open', 600)['named']))}} points for the code-only agent at 600 M frames (planned comparisons) and {{n(min(c('lstm', 500, x)['sd'] for x in ['u20 - gc100', 'prop10 - u20', 'mec - u20']))}} to {{n(max(c('lstm', 500, x)['sd'] for x in ['u20 - gc100', 'prop10 - u20', 'mec - u20']))}} for the LSTM agents at 500 M. What holds for the code-only agent need not hold for an agent that sees and remembers.
- **Spread.** The recorded amount is the width Redman et al. used to model their longest recorded module (R12). Over all eight modules cells differ about half as much. Three times that width is beyond anything recorded. The planned test of spread is the one at 300 M frames. The scores at 600 M come from a continuation that was decided after a first look. No learning curve has levelled off at 600 M, so the scores do not show whether spread gives a better agent in the end or a faster one. The single module without spread stays at the score of an agent that only searches, so the gain of {{sg(c('open', 600, 'm1var - m1')['diff'], 0)}} points with one module is measured from that floor.
- **One door room.** One layout for all agents. A different layout could give a different answer.
- **Look-ahead and walls.** The look-ahead point is the position plus the shift along the direction of travel. It is not stopped by walls. With a 20 cm look-ahead the point is a place the agent itself can never be (outside the room, inside a wall, or closer than 8 cm to one) for about 11 % of positions and directions in the open room and 21 % in the door room. With a 4 cm look-ahead this is 2 % and 4 %.
- **Goal size.** The remembered goal code is taken where the agent enters the goal zone, a circle of 30 cm radius. A look-ahead of about that length marks a point near the goal's centre. The useful look-ahead is therefore tied to the size of the goal.
- **Size of the field moves.** The 6 % by which fields are moved is our own choice, not a measured value.
- **Recorded look-aheads.** The two sources differ by a factor of about three. They use different animals, tasks and criteria. Both analyses leave out cells that still show a clear grid pattern at zero shift. In Ouchi & Fujisawa the rule is stricter, which probably thins out small look-aheads. That is our reading of their criteria, not a statement in the paper. In the lab analysis the smallest step is 2 cm and a fifth of the cells sit on it.
- **Trainable look-aheads.** Each look-ahead moves by at most 1 mm per update. In the control runs chance alone moved a look-ahead by up to {{n(max(abs(v - s0) for g, s0 in [('lzeroX_open', 0), ('lu20X_open', 20), ('lzeroX_door', 0), ('lu20X_door', 20), ('lzeroX_mix', 0), ('lu20X_mix', 20)] for v in S['learned']['groups'][g]['mean_cm']))}} cm over a whole run. Differences of a few centimetres between agents or starts are therefore noise. Most look-aheads were still moving when training stopped, so the end values are not where training would settle.
<!--IF tg_done()-->
- **Trainable spacing and orientation.** These runs are exploratory and have no planned test. The spread and the score gaps were still growing when training stopped, so the end values depend on the step size and on the length of training. The control redraws the direction of every step. Real noise carries over from one update to the next, which is why a trained spread counts only if its ratio to the control, with its whole 95 % interval, lies above 1.2. A cell's map is scaled and turned about the centre of the room and its phase is fixed, so the two numbers move fields near the walls further than fields in the centre. Such moves are counted as spread here. Trained minus control mixes the amount of spread with where each cell went. The mean spacing of the modules changed as well, so by the plan the gain is credited to training the two numbers as a whole, not to spread alone. The trained code also changes together with the agent, which a fixed code does not. The direct test was not run: fresh agents on the final code, against the same code with each cell's two numbers shuffled among the cells of its module. The door room, the LSTM agents, trainable phases and a start from a spread code were not run either.
<!--END-->
- **Runs added later.** The continuation to 600 M frames and the two codes added in the door room and the LSTM agents were decided after early looks at the scores. They are not planned tests.
- **Tests run again.** A spot machine can be switched off while it writes a test result, which leaves an empty file. {{n_refilled}} of the 200-episode lesion tests were lost this way and were run again from the saved final network, with the same test on a different GPU (`data/refilled_tests.json`). No training score is affected.
- **Cost.** {{COST_LINE}}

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
<!--IF tg_done()-->
| trainable spacing and orientation over training | `data/learned_lattice.csv` |
| scores and spread of these runs at every 100 M frames | `data/trained_course.csv` |
| spacing and orientation change of every cell at the end | `data/learned_lattice_cells.json` |
| training with trainable spacing and orientation | `code/train.py --learn_lattice 1 --lattice_lr <rate>` (control: add `--lattice_scramble 1`) |
<!--END-->
| door-room trips that need the door and trips that do not | `data/door_eval.json` |
| LSTM agents tested room by room | `data/lstm_rooms.csv` |
| codes | `code/codes_var.py`, `code/codes_data.py` (recorded look-aheads), `scripts/codes/matrix.py` (run list) |
| training with trainable look-aheads | `code/train.py --learn_shift` |
| analysis, figures, this page | `scripts/codes/analyse.py`, `door_eval.py`, `extras.py`, `figures.py`, `render_readme.py` |
| tests run again after a machine stopped | `scripts/codes/fill_tests.py`, `data/refilled_tests.json` |
| properties of the codes themselves | `scripts/codes/code_stats.py`, `data/code_stats.json` |
| cloud runs | `scripts/codes/fleet.py`, `scripts/codes/launch.py` |

To train one agent: `python -m code.train --cond pgc33 --pgc_shift_rule spacing --pgc_shift_frac 0.10 --seed 1 --policy ff --vision heading_only --encoder_norm layernorm --lr 3e-4 --rms_eps 1e-5 --rooms DO1 --frames 600000000 --out <dir>` (the 10 % code in the door room). `python scripts/launch_matrix.py --matrix_json <file> --dry_run` prints the command of every run of a block written by `python -m scripts.codes.matrix <block> --out <file>`. The run directories are not in the repository.
