# When training can shape the grid

**The big question.** A grid cell fires at places that form a regular pattern. Two numbers set the size and the angle of that pattern: its spacing and its orientation. Our grid code is the activity of 512 such cells in four groups, called modules, and all cells of a module share the same two numbers. If training can change these numbers for each cell, how does it change them, and does the agent then find its goal more often?

**Short answer.** Training changes both numbers. The cells of a module come to differ, 1.6 to 2.5 times as much as in controls that take random steps of the same size. The spacing also grows. After 600 million frames of training the agent scores 53 points per episode with small training steps and 71 with large ones. The controls score 33 and 43, and the regular grid 35. As with codes whose cells differ from the start, most of the gain comes in the second half of training. These runs cannot tell which part of the change gives the higher score. The experiment is exploratory, so the numbers are estimates without a planned statistical test.

## 1. What was the agent trying to do?

The agent is a neural network that learns by trial and error. It had 90 seconds, called an episode, to find an invisible goal as many times as possible in an open square room, 2.5 m on each side. Each time it reached the goal it earned 10 points and was dropped somewhere else in the room. The goal did not move during an episode. So the first trip tested how well the agent could search. Later trips tested how well it could get back to a place it already knew.

This is the simplest agent of the [main study](../../README.md). It does not see the room. Its only image shows which way it faces, and it has no memory of its own. At every moment it is given the grid code of the place where it is, and the grid code of the place where it last reached the goal. So the grid code is its only source of position.

Training is counted in frames. An episode is 5,400 frames, and every agent trained for 600 million frames, about 110,000 episodes.

## 2. What could training change?

The grid code has four modules of 128 cells. A grid cell fires at places that form a regular pattern across the room (Figure 1, left). Its **spacing** is the distance between neighbouring places. Its **orientation** is the direction of the rows. The four modules have spacings of 40, 57, 81 and 115 cm.

In the regular grid all cells of a module have the same spacing and the same orientation. Their patterns are copies of each other, shifted across the room.

In these runs every cell has two numbers that training can change. One stretches or shrinks the cell's pattern, by at most 50 %. The other turns it. The pattern is stretched and turned around the centre of the room, so the places near the walls move most. Both numbers start at zero, so every agent starts with the regular grid. The reward that trains the agent trains these numbers too.

![what training can change](figures/what_training_changes.png)

*Figure 1. Left: one grid cell. Each dot is a place where it fires. Dashed line: one row of places. Middle and right: three cells of the 81 cm module, drawn as a large ring, a small ring and a dot. Each pattern is shifted so that one of its places sits on the centre of the room. Middle: at the start of training the three patterns are the same and lie on top of each other. Right: the same cells of agent 1 after training with large steps (section 3). Their spacing changed by −3.4 % (large ring), +9.0 % (small ring) and +16.1 % (dot), and their orientation by −6.8, −3.0 and −2.5°. They are the cells of this module with a small, a middle and a large change of spacing.*

## 3. What did we compare?

- **Trained.** Training changes the two numbers of every cell a little at a time. The size of these steps sets how far a number can move during a run, so we used two: small steps, and steps three times larger.
- **Random direction.** The control. Everything is the same, but at every training step each number moves up or down at random, by a step as large as in the trained code. These cells come to differ too, only without the reward steering them. There is one control for each step size.
- **Regular grid.** The code stays as it is.
- **Fixed spread.** Two codes of the [earlier experiment](../code_variations/README.md#4-does-spread-in-spacing-and-orientation-within-a-module-matter), for comparison. Every cell gets its own spacing and orientation, drawn at random before training, and keeps them. How much the cells of a module differ is called the **spread**. One code has the spread of a recorded module of real grid cells (6 % of the spacing and 1°). The other has three times that. In that experiment spread raised the score more than any other change we tried.

That makes seven codes. Each has 8 agents. Agents with the same number start from the same grid cells and the same random seed, so the codes are compared agent by agent.

## 4. What happened?

**The cells came to differ, more than by chance.** With small steps the spread reached 5.3 % of the spacing and 2.5° of orientation. That is 2.5 and 2.1 times the spread of the control. With large steps it reached 10.5 % and 5.9°, 1.6 times the control in both. Real training noise lasts a little longer than the random steps of the control, so noise alone could give up to about 1.2 times. So training kept pushing single cells in a direction that lasts. That alone does not show that the spread is useful.

![spread](figures/spread.png)

*Figure 2. The spread during training: how much the cells of a module differ (the standard deviation over its 128 cells, averaged over the four modules). Left: spacing. Right: orientation. Teal: trained. Grey and dashed: random direction. Light: small steps. Dark: large steps. Thin lines: single agents. Thick lines: the average of the 8 agents.*

**The spacing grew too.** Averaged over all 512 cells, the spacing grew in every trained agent. With large steps all four modules grew in every agent, by 3.4 to 9.4 % on average. With small steps the 81 and 115 cm modules grew in every agent (by 6.1 and 1.8 %), and the two smaller ones in 6 of 8. The controls show no such change. So any gain in score cannot be credited to the spread within a module alone.

![spacing change](figures/spacing_change.png)

*Figure 3. How much the spacing of each cell had changed at the end of training. All cells of the 8 agents are counted together. Filled: trained. Dashed line: random direction. Left: small steps. Right: large steps. The trained shape is wider because the trained cells differ more. It lies further to the right because their spacing grew. No cell can change by more than 50 %. With large steps a few cells reach that limit, at the right edge. The two panels have different vertical scales.*

**Most of the lead built up in the second half of training.** Average score of the 8 agents during training:

| | 100 M | 200 M | 300 M | 400 M | 500 M | 600 M |
|---|---|---|---|---|---|---|
| regular grid | 21.7 | 24.1 | 26.1 | 28.9 | 31.8 | 34.9 |
| small steps, random direction | 21.8 | 23.8 | 25.0 | 27.2 | 29.9 | 32.6 |
| **small steps, trained** | **22.1** | **24.2** | **25.8** | **30.1** | **39.7** | **52.7** |
| large steps, random direction | 22.4 | 24.1 | 26.3 | 31.5 | 37.7 | 43.4 |
| **large steps, trained** | **22.5** | **25.5** | **32.2** | **44.3** | **57.8** | **71.4** |
| fixed spread of a recorded module | 22.2 | 25.0 | 29.4 | 35.6 | 44.4 | 53.6 |
| fixed spread, three times that | 23.1 | 29.6 | 41.7 | 58.1 | 70.6 | 78.5 |
| *small steps: trained minus random* | *+0.3* | *+0.4* | *+0.9* | *+2.9* | *+9.8* | *+20.1* |
| *large steps: trained minus random* | *+0.1* | *+1.4* | *+6.0* | *+12.8* | *+20.1* | *+28.1* |

*M: million frames of training. Each number is the average score over the 25 million frames before that point. Bold: the trained codes. Italic: how far each trained code is ahead of its control (computed before rounding). The [plan](../code_variations/PLAN.md) fixed 600 million frames as the point to report. The other columns show how the runs unfolded.*

- Until 200 million frames the regular grid, the controls and the trained codes are within 1.7 points of each other. Then the trained codes pull away from their controls, earlier with large steps than with small ones (last two rows).
- At the end the trained code is 20.1 ± 4.7 points above its control with small steps, and ahead in 7 of 8 agents. With large steps it is 28.1 ± 4.2 points above, and ahead in 8 of 8. A ± is the standard error over the 8 agents.
- The fixed codes also gain most in the second half, although their spread is there from the first frame. The code with the recorded spread is 3.3 points ahead of the regular grid after 300 million frames and 18.7 after 600 million.
- The agents differ a lot (Figure 4, right). With small steps 2 of the 8 trained agents were still under 30 points at the end, about the level of the control.

![scores](figures/scores.png)

*Figure 4. Left: score during training, average of the 8 agents. Teal: trained. Grey and dashed: random direction. Light: small steps. Dark: large steps. Blue: codes that do not change during training, darker with more spread. Right: every agent after 600 million frames. Open circles: random direction. Short line: the average. A grey line joins each trained agent to the control agent of the same step size that started from the same cells.*

**Random drift helps less.** The control with large steps ends 8.5 ± 2.5 points above the regular grid, so random spread of that size helps too. Part of the gain with large steps therefore comes from spread of any kind. The control with small steps makes no clear difference (−2.3 ± 1.9 points). The control with large steps has more spread on average than the trained code with small steps (Figure 2). It still ends 9.3 ± 2.8 points lower. This gap opened late: after 500 million frames it was 2.0 points. So the amount of spread alone does not explain the lead.

**Compared with a fixed spread.** With small steps there is no clear difference from the fixed code with the recorded spread (−0.9 ± 4.1 points). With large steps the trained code ends 17.9 ± 3.6 points above that code. It ends 7.0 ± 3.6 below the code with three times the spread, which could be chance. For the spread they reached, the trained agents score about as well as the fixed codes. In a plot of score against spread, about half of the trained agents lie above the line that joins the averages of the fixed codes, at both step sizes ([Figure 11](../code_variations/README.md#7-do-fixed-codes-point-to-a-property-worth-training), bottom right). Most control agents (12 of 16) lie below it. So these runs do not show that training placed the cells better than a random draw. The fixed codes have their spread from the first frame, and the trained codes build theirs during the run. So a lower score than a fixed code does not mean that the trained spread is worse.

**Most of the gain is in getting back to the goal.** At the end we tested every agent's final network for 200 more episodes. In this test the trained codes led their controls by 24.5 points with small steps and by 26.4 with large steps. Then we switched off the input that tells the agent where it last reached the goal. The leads fell to 3.6 and 2.6 points. So most of the gain is in returning to a goal the agent has already found. The fixed spread showed the same in the earlier experiment.

## 5. What can we not say yet?

- **Which part of the change helps.** The cells of a module differ more, the spacing is larger, and the code changes in step with what the agent learns. The gain may come from any of these, or from which cell got which change. These runs cannot tell them apart.
- **Places near the walls.** Training may use the two numbers just to move the places near the walls, which move most. Our measure of spread counts that too.
- **Where training ends.** The leads were still growing when the runs stopped. The spread a code reaches depends on the step size and on how long training runs. So we do not compare the trained spread with the spread of real grid cells.
- **Other rooms and agents.** These runs used the open room and the agent without memory. Three times the recorded spread helped far less in a room with a door and an obstacle (+9.0 ± 3.2 points, against +43.6 ± 3.4 in the open room). In agents with vision and memory, trained in a mix of changed rooms, its gain was not clear (+4.8 ± 2.7).
- **How sure the numbers are.** The experiment is exploratory. Before any score was looked at, the [plan](../code_variations/PLAN.md) fixed the readouts at 600 million frames and how to read them. It set no statistical test. The test with the goal input switched off was not in the plan. The 95 % intervals and every comparison are on the [details page](../code_variations/DETAILS.md#trainable-spacing-and-orientation-added-on-28-november).

## 6. What would come next?

Train new agents with the code that training found, now kept fixed. Train others with the same code after shuffling each cell's two numbers among the cells of its module. Both codes have the same spread and the same module spacings. If the first scores higher, it matters which cell got which change. We have not run this.

[Full statistics](../code_variations/DETAILS.md#trainable-spacing-and-orientation-added-on-28-november) · [All tables](../code_variations/RESULTS.md) · [Plan](../code_variations/PLAN.md) · [The other code variations](../code_variations/README.md)
