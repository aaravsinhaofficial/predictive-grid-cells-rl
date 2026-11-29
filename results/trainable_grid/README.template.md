# When training can shape the grid

**The big question.** A grid cell fires at places that form a regular pattern. Two numbers set the size and the angle of that pattern: its spacing and its orientation. Our grid code is the activity of 512 such cells in four groups, called modules, and all cells of a module share the same two numbers. If training can change these numbers for each cell, how does it change them, and does the agent then find its goal more often?

**Short answer.** Training changes both numbers. The cells of a module come to differ, {{n(min(tgs(a, k)['mean'] for a in ['lgrid', 'lgrid3'] for k in ['lat_s_sd_ratio', 'lat_o_sd_ratio']))}} to {{n(max(tgs(a, k)['mean'] for a in ['lgrid', 'lgrid3'] for k in ['lat_s_sd_ratio', 'lat_o_sd_ratio']))}} times as much as in controls that take random steps of the same size. The spacing also grows. After 600 million frames of training the agent scores {{n(tg('lgrid', 'score'), 0)}} points per episode with small training steps and {{n(tg('lgrid3', 'score'), 0)}} with large ones. The controls score {{n(tg('lgridX', 'score'), 0)}} and {{n(tg('lgrid3X', 'score'), 0)}}, and the regular grid {{sc('open', 600, 'gc100', 0)}}. As with codes whose cells differ from the start, most of the gain comes in the second half of training. These runs cannot tell which part of the change gives the higher score. The experiment is exploratory, so the numbers are estimates without a planned statistical test.

## 1. What was the agent trying to do?

The agent is a neural network that learns by trial and error. It had 90 seconds, called an episode, to find an invisible goal as many times as possible in an open square room, 2.5 m on each side. Each time it reached the goal it earned 10 points and was dropped somewhere else in the room. The goal did not move during an episode. So the first trip tested how well the agent could search. Later trips tested how well it could get back to a place it already knew.

This is the simplest agent of the [main study](../../README.md). It does not see the room. Its only image shows which way it faces, and it has no memory of its own. At every moment it is given the grid code of the place where it is, and the grid code of the place where it last reached the goal. So the grid code is its only source of position.

Training is counted in frames. An episode is 5,400 frames, and every agent trained for 600 million frames, about 110,000 episodes.

## 2. What could training change?

The grid code has four modules of 128 cells. A grid cell fires at places that form a regular pattern across the room (Figure 1, left). Its **spacing** is the distance between neighbouring places. Its **orientation** is the direction of the rows. The four modules have spacings of 40, 57, 81 and 115 cm.

In the regular grid all cells of a module have the same spacing and the same orientation. Their patterns are copies of each other, shifted across the room.

In these runs every cell has two numbers that training can change. One stretches or shrinks the cell's pattern, by at most 50 %. The other turns it. The pattern is stretched and turned around the centre of the room, so the places near the walls move most. Both numbers start at zero, so every agent starts with the regular grid. The reward that trains the agent trains these numbers too.

![what training can change](figures/what_training_changes.png)

*Figure 1. Left: one grid cell. Each dot is a place where it fires. Dashed line: one row of places. Middle and right: three cells of the {{IDEA['module_cm']}} cm module, drawn as a large ring, a small ring and a dot. Each pattern is shifted so that one of its places sits on the centre of the room. Middle: at the start of training the three patterns are the same and lie on top of each other. Right: the same cells of agent {{IDEA['agent']}} after training with large steps (section 3). Their spacing changed by {{sg(IDEA['spacing_change_percent'][0])}} % (large ring), {{sg(IDEA['spacing_change_percent'][1])}} % (small ring) and {{sg(IDEA['spacing_change_percent'][2])}} % (dot), and their orientation by {{sg(IDEA['orientation_change_deg'][0])}}, {{sg(IDEA['orientation_change_deg'][1])}} and {{sg(IDEA['orientation_change_deg'][2])}}°. They are the cells of this module with a small, a middle and a large change of spacing.*

## 3. What did we compare?

- **Trained.** Training changes the two numbers of every cell a little at a time. The size of these steps sets how far a number can move during a run, so we used two: small steps, and steps three times larger.
- **Random direction.** The control. Everything is the same, but at every training step each number moves up or down at random, by a step as large as in the trained code. These cells come to differ too, only without the reward steering them. There is one control for each step size.
- **Regular grid.** The code stays as it is.
- **Fixed spread.** Two codes of the [earlier experiment](../code_variations/README.md#4-does-spread-in-spacing-and-orientation-within-a-module-matter), for comparison. Every cell gets its own spacing and orientation, drawn at random before training, and keeps them. How much the cells of a module differ is called the **spread**. One code has the spread of a recorded module of real grid cells (6 % of the spacing and 1°). The other has three times that. In that experiment spread raised the score more than any other change we tried.

That makes seven codes. Each has 8 agents. Agents with the same number start from the same grid cells and the same random seed, so the codes are compared agent by agent.

## 4. What happened?

**The cells came to differ, more than by chance.** With small steps the spread reached {{n(tg('lgrid', 's'))}} % of the spacing and {{n(tg('lgrid', 'o'))}}° of orientation. That is {{n(tgs('lgrid', 'lat_s_sd_ratio')['mean'])}} and {{n(tgs('lgrid', 'lat_o_sd_ratio')['mean'])}} times the spread of the control. With large steps it reached {{n(tg('lgrid3', 's'))}} % and {{n(tg('lgrid3', 'o'))}}°, {{(n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) + ' times the control in both') if n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) == n(tgs('lgrid3', 'lat_o_sd_ratio')['mean']) else (n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) + ' and ' + n(tgs('lgrid3', 'lat_o_sd_ratio')['mean']) + ' times the control')}}. Real training noise lasts a little longer than the random steps of the control, so noise alone could give up to about 1.2 times. So training kept pushing single cells in a direction that lasts. That alone does not show that the spread is useful.

![spread](figures/spread.png)

*Figure 2. The spread during training: how much the cells of a module differ (the standard deviation over its 128 cells, averaged over the four modules). Left: spacing. Right: orientation. Teal: trained. Grey and dashed: random direction. Light: small steps. Dark: large steps. Thin lines: single agents. Thick lines: the average of the 8 agents.*

**The spacing grew too.** {{'Averaged over all 512 cells, the spacing grew in every trained agent.' if tg_all_grew('lgrid') and tg_all_grew('lgrid3') else '??'}} With large steps {{'all four modules grew in every agent' if all(x['pos'] == x['n'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']) else '??'}}, by {{n(min(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} to {{n(max(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} % on average. With small steps {{'the 81 and 115 cm modules grew in every agent' if [x['pos'] == x['n'] for x in T['spread']['open']['600']['module_means']['lgrid']['s']] == [False, False, True, True] else '??'}} (by {{n(T['spread']['open']['600']['module_means']['lgrid']['s'][2]['diff'])}} and {{n(T['spread']['open']['600']['module_means']['lgrid']['s'][3]['diff'])}} %), and the two smaller ones in {{k(T['spread']['open']['600']['module_means']['lgrid']['s'][0]) if k(T['spread']['open']['600']['module_means']['lgrid']['s'][0]) == k(T['spread']['open']['600']['module_means']['lgrid']['s'][1]) else '??'}}. The controls show no such change. So any gain in score cannot be credited to the spread within a module alone.

![spacing change](figures/spacing_change.png)

*Figure 3. How much the spacing of each cell had changed at the end of training. All cells of the 8 agents are counted together. Filled: trained. Dashed line: random direction. Left: small steps. Right: large steps. The trained shape is wider because the trained cells differ more. It lies further to the right because their spacing grew. No cell can change by more than 50 %. With large steps a few cells reach that limit, at the right edge. The two panels have different vertical scales.*

**Most of the lead built up in the second half of training.** Average score of the 8 agents during training:

{{t_course()}}

*M: million frames of training. Each number is the average score over the 25 million frames before that point. Bold: the trained codes. Italic: how far each trained code is ahead of its control (computed before rounding). The [plan](../code_variations/PLAN.md) fixed 600 million frames as the point to report. The other columns show how the runs unfolded.*

- Until 200 million frames the regular grid, the controls and the trained codes are within {{n(max(crrange(100), crrange(200)))}} points of each other. Then the trained codes pull away from their controls, earlier with large steps than with small ones (last two rows).
- At the end the trained code is {{n(tgc('lgrid - lgridX')['diff'])}} ± {{n(tgc('lgrid - lgridX')['sem'])}} points above its control with small steps, and ahead in {{k(tgc('lgrid - lgridX'))}} agents. With large steps it is {{n(tgc('lgrid3 - lgrid3X')['diff'])}} ± {{n(tgc('lgrid3 - lgrid3X')['sem'])}} points above, and ahead in {{k(tgc('lgrid3 - lgrid3X'))}}. A ± is the standard error over the 8 agents.
- The fixed codes also gain most in the second half, although their spread is there from the first frame. The code with the recorded spread is {{n(c('open', 300, 'gcvar - gc100')['diff'])}} points ahead of the regular grid after 300 million frames and {{n(c('open', 600, 'gcvar - gc100')['diff'])}} after 600 million.
- The agents differ a lot (Figure 4, right). With small steps {{sum(1 for x in T['scores']['open']['600']['codes']['lgrid']['seeds'].values() if x < 30)}} of the 8 trained agents were still under 30 points at the end, about the level of the control.

![scores](figures/scores.png)

*Figure 4. Left: score during training, average of the 8 agents. Teal: trained. Grey and dashed: random direction. Light: small steps. Dark: large steps. Blue: codes that do not change during training, darker with more spread. Right: every agent after 600 million frames. Open circles: random direction. Short line: the average. A grey line joins each trained agent to the control agent of the same step size that started from the same cells.*

**Random drift helps less.** The control with large steps ends {{n(tgc('lgrid3X - gc100')['diff'])}} ± {{n(tgc('lgrid3X - gc100')['sem'])}} points above the regular grid, so random spread of that size helps too. Part of the gain with large steps therefore comes from spread of any kind. The control with small steps makes no clear difference ({{d(tgc('lgridX - gc100'))}} points). The control with large steps has more spread on average than the trained code with small steps (Figure 2). It still ends {{n(tgc('lgrid - lgrid3X')['diff'])}} ± {{n(tgc('lgrid - lgrid3X')['sem'])}} points lower. This gap opened late: after 500 million frames it was {{n(crlead('lgrid', 500, 'lgrid3X'))}} points. So the amount of spread alone does not explain the lead.

**Compared with a fixed spread.** With small steps there is no clear difference from the fixed code with the recorded spread ({{d(tgc('lgrid - gcvar'))}} points). With large steps the trained code ends {{n(tgc('lgrid3 - gcvar')['diff'])}} ± {{n(tgc('lgrid3 - gcvar')['sem'])}} points above that code. It ends {{n(abs(tgc('lgrid3 - gcvar3')['diff']))}} ± {{n(tgc('lgrid3 - gcvar3')['sem'])}} below the code with three times the spread, which could be chance. For the spread they reached, the trained agents score about as well as the fixed codes. In a plot of score against spread, {{'about half of the trained agents lie above the line that joins the averages of the fixed codes, at both step sizes' if all(3 <= tg_above(a) <= 5 for a in ['lgrid', 'lgrid3']) else '??'}} ([Figure 11](../code_variations/README.md#7-do-fixed-codes-point-to-a-property-worth-training), bottom right). Most control agents ({{16 - tg_above('lgridX') - tg_above('lgrid3X')}} of 16) lie below it. So these runs do not show that training placed the cells better than a random draw. The fixed codes have their spread from the first frame, and the trained codes build theirs during the run. So a lower score than a fixed code does not mean that the trained spread is worse.

**Most of the gain is in getting back to the goal.** At the end we tested every agent's final network for 200 more episodes. In this test the trained codes led their controls by {{n(tgt('lgrid') - tgt('lgridX'))}} points with small steps and by {{n(tgt('lgrid3') - tgt('lgrid3X'))}} with large steps. Then we switched off the input that tells the agent where it last reached the goal. The leads fell to {{n(tgt('lgrid', 'no_goal') - tgt('lgridX', 'no_goal'))}} and {{n(tgt('lgrid3', 'no_goal') - tgt('lgrid3X', 'no_goal'))}} points. So most of the gain is in returning to a goal the agent has already found. The fixed spread showed the same in the earlier experiment.

## 5. What can we not say yet?

- **Which part of the change helps.** The cells of a module differ more, the spacing is larger, and the code changes in step with what the agent learns. The gain may come from any of these, or from which cell got which change. These runs cannot tell them apart.
- **Places near the walls.** Training may use the two numbers just to move the places near the walls, which move most. Our measure of spread counts that too.
- **Where training ends.** The leads were still growing when the runs stopped. The spread a code reaches depends on the step size and on how long training runs. So we do not compare the trained spread with the spread of real grid cells.
- **Other rooms and agents.** These runs used the open room and the agent without memory. Three times the recorded spread helped far less in a room with a door and an obstacle ({{d(c('door', 600, 'gcvar3 - gc100'))}} points, against {{d(c('open', 600, 'gcvar3 - gc100'))}} in the open room). In agents with vision and memory, trained in a mix of changed rooms, its gain was not clear ({{d(c('lstm', 500, 'gcvar3 - gc100'))}}).
- **How sure the numbers are.** The experiment is exploratory. Before any score was looked at, the [plan](../code_variations/PLAN.md) fixed the readouts at 600 million frames and how to read them. It set no statistical test. The test with the goal input switched off was not in the plan. The 95 % intervals and every comparison are on the [details page](../code_variations/DETAILS.md#trainable-spacing-and-orientation-added-on-28-november).

## 6. What would come next?

Train new agents with the code that training found, now kept fixed. Train others with the same code after shuffling each cell's two numbers among the cells of its module. Both codes have the same spread and the same module spacings. If the first scores higher, it matters which cell got which change. We have not run this.

[Full statistics](../code_variations/DETAILS.md#trainable-spacing-and-orientation-added-on-28-november) · [All tables](../code_variations/RESULTS.md) · [Plan](../code_variations/PLAN.md) · [The other code variations](../code_variations/README.md)
