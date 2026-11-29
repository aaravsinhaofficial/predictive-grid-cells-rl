# Which changes to the grid code matter?

**The big question.** At the meeting on 22 November we listed seven follow-ups. Six of them change something about the spatial code the agent receives. One is a check of what the network is fed. Does any change make the code better to navigate with?

**Short answer.** Spread helps most. When every cell has its own spacing and orientation (follow-up 4), the agent scores {{sc('open', 600, 'gc100', 0)}} points with no spread, {{sc('open', 600, 'gcvar', 0)}} with the spread of a recorded module and {{sc('open', 600, 'gcvar3', 0)}} with three times as much, after 600 million frames. At the planned check after 300 million the recorded spread added {{n(c('open', 300, 'gcvar - gc100')['diff'])}} points, about as much as predictive cells. No curve has levelled off, so spread may only get the agent there sooner. In the door room three times the spread adds {{n(c('door', 600, 'gcvar3 - gc100')['diff'])}} points, far less than in the open room. In the LSTM agents the gain is not clear ({{d(c('lstm', 500, 'gcvar3 - gc100'))}}). {{("In the open room we also let training set each cell's spacing and orientation, starting from no spread. The cells drift apart further than by chance, and the average spacing of the modules grows. The agent then scores " + n(tg('lgrid', 'score'), 0) + " points with small training steps and " + n(tg('lgrid3', 'score'), 0) + " with large ones, against " + n(tg('lgridX', 'score'), 0) + " and " + n(tg('lgrid3X', 'score'), 0) + " for controls whose cells drift at random. These runs cannot tell which part of the change gives the higher score.") if tg_done() else ''}}

How far the predictive cells look ahead matters less. About 20 cm straight ahead gives {{n(min(score('open', 600, x) for x in ['u20', 'prop27', 'rand', 'mec']), 0)}} to {{n(max(score('open', 600, x) for x in ['u20', 'prop27', 'rand', 'mec']), 0)}} points however the look-aheads are distributed. Under 10 cm gives {{n(min(score('open', 600, x) for x in ['prop10', 'gard']), 0)}} to {{n(max(score('open', 600, x) for x in ['prop10', 'gard']), 0)}}. The 10 % shift did not beat 20 cm in either room. Shear and moved fields made no clear difference. Look-aheads that are trained with the agent move forward on their own. The most realistic code we built (Ouchi & Fujisawa look-aheads with the recorded spread, shear and moved fields) scores {{sc('open', 600, 'mecreal', 0)}} points, against {{sc('open', 600, 'u20', 0)}} for the 20 cm code used so far.

| | what changed | frames | score difference | agents higher | reading |
|---|---|---|---|---|---|
{{row('1 | look-ahead 10 % of spacing instead of 20 cm | 600 M', 'open', 600, 'prop10 - u20')}}
{{row('1 | the same in the door room | 600 M', 'door', 600, 'prop10 - u20')}}
{{row('3 | look-aheads of Ouchi & Fujisawa instead of 20 cm | 600 M', 'open', 600, 'mec - u20')}}
{{row('3 | look-aheads of the lab recordings instead of 20 cm | 600 M', 'open', 600, 'gard - u20')}}
{{row('4 | spread of spacing and orientation, as recorded | 300 M', 'open', 300, 'gcvar - gc100')}}
{{row('4 | three times that spread | 300 M', 'open', 300, 'gcvar3 - gc100')}}
{{row('4 | one module with spread instead of one module without | 300 M', 'open', 300, 'm1var - m1')}}
{{row('5 | sheared grid | 300 M', 'open', 300, 'gcshear - gc100')}}
{{row('5 | fields moved off the grid | 300 M', 'open', 300, 'gcjit - gc100')}}
{{row('6 | look-ahead 27 % of spacing instead of random | 600 M', 'open', 600, 'prop27 - rand')}}
{{row('6 | two look-ahead distances instead of one | 300 M', 'open', 300, 'two - u20')}}
{{row('6 | looking sideways instead of ahead | 600 M', 'open', 600, 'side - u20')}}

*First column: the number of the follow-up. Frames: the length of training, fixed before the runs. Score difference: points per episode ± standard error over 8 pairs of agents. 10 points are one goal. Open room unless stated. "No clear difference" means it could be chance. Follow-ups 2 and 7 have no row.*

## How do the tests work?

**The agent.** Most tests use the simplest agent of the [main study](../../README.md). It has no memory, and the picture it sees tells it only which way it faces. So the code is its only source of position.

**The rooms.** The original open room, and a room with a wall, a door and an obstacle that the agent cannot see.

![rooms](figures/rooms.png)

*Figure 1. The two rooms from above. Green circle: the hidden goal. Black dot and arrow: the agent and a point 20 cm ahead of it. Grey: the wall. The gap in it is the door. Purple: the obstacle. Coloured edges: the four outer walls.*

**The codes.** Every code has 512 grid cells in four modules, with grid spacings of 40, 57, 81 and 115 cm. In the codes with predictive cells, the same 169 cells are predictive. A predictive cell fires for the place a fixed distance ahead of the agent. We call that distance its look-ahead. The meeting notes call it the shift. One thing changes at a time.

![codes](figures/codes.png)

*Figure 2. Top: the look-ahead of every predictive cell in seven codes. One dot is one cell. Each column of dots is one module. Short grey line: half the module's grid spacing. Bottom left: the direction of the look-ahead (orange) against the direction of travel (grey). Bottom right: firing fields of an example cell on the regular grid (grey circles) and in the changed code (blue dots). In the spread panel the three shades of blue are three cells of one module.*

**The score.** 10 points each time the goal is reached in a 90 s episode. After each arrival the agent is dropped at a new place. We compare the average score over the last 25 million frames of training, in eight agents per code. Agent 1 of every code starts from the same cells, and so on, so codes are compared agent by agent. The comparisons were fixed before the runs ([plan](PLAN.md)). They can show a difference of about 5 points after 600 million frames, which is half a goal per episode.

For scale, the 20 cm code scores {{n(c('open', 600, 'u20 - gc100')['diff'], 0)}} points more than the grid-only code after 600 million frames. In the main study it was {{n(blk('open', 600)['rerun_check']['old_gap']['diff'], 0)}}, with runs that reached 600 million frames in two stages ([details](DETAILS.md#open-room-after-300-m-frames-follow-ups-4-5-and-6)).

## 1. Does a 10 % shift do better than 20 cm?

**What we did.** Each module got one look-ahead of 10 % of its grid spacing: 4.0, 5.7, 8.1 and 11.5 cm. The code used so far looks 20 cm ahead in every module.

**What we found.** No.

| | grid only | 10 % of spacing | 20 cm | 10 % minus 20 cm | agents higher |
|---|---|---|---|---|---|
| open room | {{sc('open', 600, 'gc100')}} | {{sc('open', 600, 'prop10')}} | {{sc('open', 600, 'u20')}} | {{d(c('open', 600, 'prop10 - u20'))}} | {{k(c('open', 600, 'prop10 - u20'))}} |
| door room | {{sc('door', 600, 'gc100')}} | {{sc('door', 600, 'prop10')}} | {{sc('door', 600, 'u20')}} | {{d(c('door', 600, 'prop10 - u20'))}} | {{k(c('door', 600, 'prop10 - u20'))}} |

Neither difference is clear once the planned comparisons are counted ({{ph(c('open', 600, 'prop10 - u20'))}} and {{ph(c('door', 600, 'prop10 - u20'))}}). The idea was that a short look-ahead helps most near a door or an obstacle. The 10 % code does lose less in the door room, by {{n(abs(blk('door', 600)['room_interaction']['diff']))}} ± {{n(blk('door', 600)['room_interaction']['sem'])}} points, but that could be chance too. Trips that lead through the door take the two codes about equally long ({{n(D['steps_door']['codes']['prop10']['mean'], 0)}} against {{n(D['steps_door']['codes']['u20']['mean'], 0)}} steps).

![open room](figures/open_shifts.png)

*Figure 3. Open room, after 600 million frames. Blue: no predictive cells. Orange: predictive cells. Top: the score. Dots: the 8 agents. Thick line: their average. Thin vertical line: how uncertain the average is. Lines across the panel: the averages of the grid-only code (blue) and the 20 cm code (orange). Bottom: each agent's score minus that of the agent that started from the same cells with the 20 cm code. Black line: the range the average difference could plausibly lie in. The other codes belong to sections 3 and 6.*

![door room](figures/door_shifts.png)

*Figure 4. The same in the door room.{{' The two codes on the right were added later (section 4).' if has('door', 600, 'gcvar3', 'mecreal') else ''}}*

## 2. What enters the policy LSTM?

This is the LSTM agent of the room-change study. Its LSTM has 256 units and gets 1,287 numbers per step. They are joined end to end and go straight in. No layer in between shrinks or mixes them.

![inputs](figures/lstm_inputs.png)

*Figure 5. The 1,287 inputs of the LSTM, drawn to scale. The two thin lines at the right end are the last action and the last reward.*

- **Vision, 256.** A convolutional network reduces the 84 × 84 image to 256 numbers. This is the only input that is reduced.
- **Code now, 512, and code at the goal, 512.** Every cell enters as its own number. Together they are 80 % of the inputs.
- **Last action, 6, and last reward, 1.**

## 3. What do recorded MEC shifts look like, and does a code built from them do better?

**What we looked at.** Two sets of recorded predictive grid cells.

- **Ouchi & Fujisawa (2024), 305 cells.** They look 22.5 cm ahead on average, which is 27 % of their own grid spacing. Cells with a larger spacing look further ahead.
- **The lab's own analysis of the Gardner recordings, 108 cells, not published.** They look 8 cm ahead on average, about a tenth of the grid spacing, and half of them 6 cm or less. That is close to the 10 % of follow-up 1 and less than the 10 to 20 cm recalled at the meeting. The look-ahead does not grow with spacing.

![recorded](figures/recorded_shifts.png)

*Figure 6. Look-ahead of recorded predictive grid cells, in centimetres (left) and as a fraction of grid spacing (right). Green bars: the lab's analysis of the Gardner recordings. Violet line: a bell curve with the average and width of Ouchi & Fujisawa, not their data. Vertical lines: the 10 % of follow-up 1 and the 27 % average of Ouchi & Fujisawa.*

**What we built.** One code from each. In the Ouchi & Fujisawa code every predictive cell draws its own look-ahead, as a fraction of its grid spacing, from a bell curve with their average and width. In the lab code every predictive cell gets one of the 108 recorded look-aheads. The scores are in Figures 3 and 4.

**What we found.**

- **Ouchi & Fujisawa code.** As good as the 20 cm code: {{d(c('open', 600, 'mec - u20'))}} points in the open room and {{d(c('door', 600, 'mec - u20'))}} in the door room. Its cells also look about 20 cm ahead on average.
- **Lab code.** {{d(c('open', 600, 'gard - u20'))}} points against the 20 cm code in the open room, ahead in {{k(c('open', 600, 'gard - u20'))}} agents. That is no better than the grid-only code. In the door room {{d(c('door', 600, 'gard - u20'))}}, which is not clear.

So of the two sets of recorded look-aheads, the long ones of Ouchi & Fujisawa are the ones that help this agent.

## 4. Does spread in spacing and orientation within a module matter?

**What we did.** In the grid-only code every cell got its own spacing and orientation, drawn from a bell curve around its module's values. The width is the one Redman et al. (2025) used to model their longest recorded module: 6 % of the spacing and 1°. Over all their modules cells differ about half as much. We also tried three times that width, which is more than recordings show, and a code with a single module, where the paper finds that spread helps most.

**What we found.** Spread helps, and more spread helps more. The planned check was after 300 million frames. The gap was still growing then, so we let the runs go on to 600 million. That part was not planned.

| score with spread minus score without | 300 million frames | 600 million frames |
|---|---|---|
| the recorded spread | {{d(c('open', 300, 'gcvar - gc100'))}} | {{d(c('open', 600, 'gcvar - gc100'))}} |
| three times that spread | {{d(c('open', 300, 'gcvar3 - gc100'))}} | {{d(c('open', 600, 'gcvar3 - gc100'))}} |
| one module, the recorded spread | {{d(c('open', 300, 'm1var - m1'))}} | {{d(c('open', 600, 'm1var - m1'))}} |
| Ouchi & Fujisawa code, the recorded spread with shear and moved fields | {{d(c('open', 300, 'mecreal - mec'))}} | {{d(c('open', 600, 'mecreal - mec'))}} |

{{'All eight differences hold in 8 of 8 agents.' if all(c('open', m_, x)['pos'] == 8 for m_ in (300, 600) for x in ['gcvar - gc100', 'gcvar3 - gc100', 'm1var - m1', 'mecreal - mec']) else '??'}} For comparison, predictive cells add {{n(c('open', 300, 'u20 - gc100')['diff'])}} points after 300 million frames and {{n(c('open', 600, 'u20 - gc100')['diff'])}} after 600 million. The single module scores {{sc('open', 600, 'm1', 0)}} points without spread, the lowest of all codes, and {{sc('open', 600, 'm1var', 0)}} with it, the highest. No curve has levelled off (Figure 8). So we cannot say yet whether spread gives a better agent in the end or only a faster one.

![lattice](figures/open_lattice.png)

*Figure 7. Open room, after 300 million frames. Read it like Figure 3. The bottom panel shows the difference to the grid-only code. "Sheared" and "moved fields" are the two changes of section 5. "Ouchi & Fujisawa + all three" has spread, shear and moved fields together.*

![spread curves](figures/spread_curves.png)

*Figure 8. Score during training in the open room. Left: four modules with no spread, the recorded spread, and three times as much. Middle: one module without and with spread. Right: the Ouchi & Fujisawa code on the regular grid, and with spread, shear and moved fields. Line: average of the 8 agents. Shaded band: how uncertain that average is. Dotted line: the planned check.*

**What the spread is used for.** In an episode the agent first searches for the goal and then returns to it again and again. The search is about as long with every code: the first goal comes after {{n(min(sr('open', 600, x, 'first_goal') for x in tested('open', 600) if x != 'm1'), 0)}} to {{n(max(sr('open', 600, x, 'first_goal') for x in tested('open', 600) if x != 'm1'), 0)}} of 1,350 steps. Only the single module without spread is slower. The returns differ. After the first goal the agent reaches it {{n(sr('open', 600, 'gc100'))}} times per 1,000 steps without spread and {{n(sr('open', 600, 'gcvar3'))}} times with spread × 3. Each agent is given the code of the place where it last reached the goal. In the final test the lead of spread × 3 is {{n(tests('open', 600)['codes']['gcvar3']['mean'] - tests('open', 600)['codes']['gc100']['mean'])}} points. With that input switched off it falls to {{n(without('open', 600, 'gcvar3') - without('open', 600, 'gc100'))}}. So about {{n(100 * (1 - (without('open', 600, 'gcvar3') - without('open', 600, 'gc100')) / (tests('open', 600)['codes']['gcvar3']['mean'] - tests('open', 600)['codes']['gc100']['mean'])), 0)}} % of the gain is in returning to a remembered place.

**Door room and LSTM agents (added later, not planned).** Two of these codes were trained there as well: spread × 3, and Ouchi & Fujisawa with all three.

<!--IF has('door', 600, 'gcvar3', 'mecreal')-->
- **Door room, 600 million frames.** Spread × 3 scores {{sc('door', 600, 'gcvar3')}} points against {{sc('door', 600, 'gc100')}} without spread ({{d(c('door', 600, 'gcvar3 - gc100'))}}, ahead in {{k(c('door', 600, 'gcvar3 - gc100'))}} agents, {{pick(c('door', 600, 'gcvar3 - gc100'), 'a clear gain', 'a clear loss', 'not clear')}}). Ouchi & Fujisawa with all three scores {{sc('door', 600, 'mecreal')}} against {{sc('door', 600, 'mec')}} without ({{d(c('door', 600, 'mecreal - mec'))}}, ahead in {{k(c('door', 600, 'mecreal - mec'))}}, {{pick(c('door', 600, 'mecreal - mec'), 'a clear gain', 'a clear loss', 'not clear')}}).
<!--END-->
<!--IF not has('door', 600, 'gcvar3', 'mecreal')-->
- **Door room.** *Still running. The numbers will be added here.*
<!--END-->
<!--IF has('lstm', 500, 'gcvar3', 'mecreal')-->
- **LSTM agents, 500 million frames.** Spread × 3 scores {{sc('lstm', 500, 'gcvar3')}} points against {{sc('lstm', 500, 'gc100')}} without spread ({{d(c('lstm', 500, 'gcvar3 - gc100'))}}, ahead in {{k(c('lstm', 500, 'gcvar3 - gc100'))}} agents, {{pick(c('lstm', 500, 'gcvar3 - gc100'), 'a clear gain', 'a clear loss', 'not clear')}}). Ouchi & Fujisawa with all three scores {{sc('lstm', 500, 'mecreal')}} against {{sc('lstm', 500, 'mec')}} without ({{d(c('lstm', 500, 'mecreal - mec'))}}, ahead in {{k(c('lstm', 500, 'mecreal - mec'))}}, {{pick(c('lstm', 500, 'mecreal - mec'), 'a clear gain', 'a clear loss', 'not clear')}}).
<!--END-->
<!--IF not has('lstm', 500, 'gcvar3', 'mecreal')-->
- **LSTM agents.** *Still running. The numbers will be added here.*
<!--END-->

<!--IF has('door', 600, 'gcvar3', 'mecreal') and has('lstm', 500, 'gcvar3', 'mecreal')-->
So spread helps far less in the door room than in the open room ({{d(c('open', 600, 'gcvar3 - gc100'))}} there), and in the LSTM agents its gain is not clear.
<!--END-->

## 5. Does deforming the grid matter?

**What we did.** Two changes to the grid-only code (Figure 2). A shear slants the whole pattern along one wall, by the amount found in rats (Stensola et al. 2015). And every firing field is moved a little in a random direction, by about 6 % of the grid spacing. That size is our own choice. None of the papers we read gives one.

**What we found.** Neither change matters. After 300 million frames the sheared grid is {{d(c('open', 300, 'gcshear - gc100'))}} points from the regular grid and the grid with moved fields {{d(c('open', 300, 'gcjit - gc100'))}} (Figure 7). After 600 million frames, which was not planned, they are {{d(c('open', 600, 'gcshear - gc100'))}} and {{d(c('open', 600, 'gcjit - gc100'))}}. That is still not clear. If shear helps at all, it helps far less than spread.

## 6. Which predictive shifts do best?

**What we did.** We kept the average look-ahead near 20 cm and changed how it is distributed over the cells.

- **Proportional or random.** 27 % of spacing in every module, against a random look-ahead between 0 and 40 cm for every cell.
- **Few or many.** One distance (20 cm), two (10 and 30 cm), or many (the random code and the two recorded codes).
- **Sideways.** 20 cm to the left of the direction of travel. And 20 cm ahead, but turned 30° to the left for half of the predictive cells and 30° to the right for the rest. That one is loosely modelled on theta sweeps (Vollan et al. 2025).

**What we found.** The distribution does not matter, as far as these tests can see.

- **Proportional or random.** {{sc('open', 600, 'prop27')}} against {{sc('open', 600, 'rand')}} points ({{d(c('open', 600, 'prop27 - rand'))}}).
- **Few or many.** Many distances minus one is {{d(blk('open', 600)['many_vs_one'])}} points over three matched pairs of codes. Two distances minus one is {{d(c('open', 300, 'two - u20'))}} after 300 million frames.
- **Sideways.** Looking to the side is {{d(c('open', 600, 'side - u20'))}} points from looking ahead. Like the 10 % code, that is not clear once the planned comparisons are counted ({{ph(c('open', 600, 'side - u20'))}}). The 30° code is {{d(c('open', 300, 'lr30 - u20'))}} after 300 million frames and {{d(c('open', 600, 'lr30 - u20'))}} after 600 million. The second number was not planned and needs a repeat.

![more shifts](figures/open_more_shifts.png)

*Figure 9. Open room, after 300 million frames. Read it like Figure 3. "All cells 20 cm" is a code in which all 512 cells look 20 cm ahead.*

## 7. Do fixed codes point to a property worth training?

**Fixed codes.** Sections 1 and 3 to 6 compare codes that do not change during training. They point to two properties.

- **Each cell's spacing and orientation.** Spread gave the largest gain, and more spread gave more.{{' We would train this next. We have not yet.' if not tg_done() and not tg_running() else ''}}{{' This is training now, at two step sizes with 8 agents each. The results will be added here.' if tg_running() else ''}}{{' We trained this as well (below).' if tg_done() else ''}}
- **How far each module looks ahead.** In the open room about 20 cm does better than under 10 cm. The goal is a circle of 30 cm radius, so the best look-ahead may depend on the size of the goal.

Shear, moved fields and the distribution of look-aheads are not worth training.

**Trainable look-aheads.** We {{'first ' if tg_done() else ''}}trained the simpler of the two properties. Each module has one look-ahead, so there are four numbers. Training adjusts them along with the agent, from a start at 0 cm or at 20 cm.

**What we found.** The look-aheads at the end of training, for the modules with 40, 57, 81 and 115 cm spacing. Each entry is the average of 4 agents.

| start | open room, 600 million frames | door room, 600 million frames | LSTM agents in the mix of rooms, 500 million frames |
|---|---|---|---|
| 0 cm | {{la('lzero_open', 0)}}, {{la('lzero_open', 1)}}, {{la('lzero_open', 2)}} and {{la('lzero_open', 3)}} cm | {{la('lzero_door', 0)}}, {{la('lzero_door', 1)}}, {{la('lzero_door', 2)}} and {{la('lzero_door', 3)}} cm | {{la('lzero_mix', 0)}}, {{la('lzero_mix', 1)}}, {{la('lzero_mix', 2)}} and {{la('lzero_mix', 3)}} cm |
| 20 cm | {{la('lu20_open', 0)}}, {{la('lu20_open', 1)}}, {{la('lu20_open', 2)}} and {{la('lu20_open', 3)}} cm | {{la('lu20_door', 0)}}, {{la('lu20_door', 1)}}, {{la('lu20_door', 2)}} and {{la('lu20_door', 3)}} cm | {{la('lu20_mix', 0)}}, {{la('lu20_mix', 1)}}, {{la('lu20_mix', 2)}} and {{la('lu20_mix', 3)}} cm |

- Training finds forward look-aheads on its own. From 0 cm every entry moved forward, and most were still rising when training stopped (Figure 10). In control runs chance alone moved a look-ahead by up to {{n(max(abs(v - s0) for g, s0 in [('lzeroX_open', 0), ('lu20X_open', 20), ('lzeroX_door', 0), ('lu20X_door', 20), ('lzeroX_mix', 0), ('lu20X_mix', 20)] for v in S['learned']['groups'][g]['mean_cm']))}} cm.
- The gap between the two starts shrank in every module. It has not closed.
- In the LSTM agents the look-aheads from 0 cm grow with the spacing of the module, as recorded look-aheads do in Ouchi & Fujisawa.
- The agents that started at 0 cm ended above the grid-only code, which is where they started: {{d(S['learned']['scores']['open']['600']['vs']['gc100']['lzero'])}} points in the open room and {{d(S['learned']['scores']['door']['600']['vs']['gc100']['lzero'])}} in the door room. No trained code scored clearly better than the fixed 20 cm code. With 4 agents these tests are weak ([details](DETAILS.md#trainable-look-aheads-follow-up-7)).

We also gave each of the 512 cells its own look-ahead in any direction (2 agents per room, 300 million frames). The cells moved {{n(min(v['fwd_mean'] for k_, v in F.items() if not k_.startswith('cfreeX')), 0)}} to {{n(max(v['fwd_mean'] for k_, v in F.items() if not k_.startswith('cfreeX')), 0)}} cm forward on average and less than 1 cm sideways.

![learned](figures/learned_lookaheads.png)

*Figure 10. The four look-aheads during training, in the agents without memory. One column per module. Top row: open room. Bottom row: door room. One line per agent. Blue: start at 0 cm. Orange: start at 20 cm. Grey: control runs that learn from a scrambled signal. Dotted line: 10 % of the module's spacing. Dashed line: 27 %.*
<!--IF tg_done()-->

**Training each cell's spacing and orientation.** The code starts as the regular grid. Each of the 512 cells has two numbers that training can change: its spacing and its orientation. They are trained along with the agent, like the look-aheads. We used two step sizes, because the step size sets how far a number can move during a run. Each has a control in which every step goes in a random direction, so its cells drift apart by chance. Open room, 600 million frames, 8 agents per row. This part was planned and run after the first write-up. It is exploratory: its numbers are estimates, not planned tests. It also has [a page of its own](../trainable_grid/README.md), which tells how the runs unfolded.

| | spread of spacing | spread of orientation | score |
|---|---|---|---|
| regular grid | 0 % | 0° | {{sc('open', 600, 'gc100')}} |
| small steps, random direction | {{n(tg('lgridX', 's'))}} % | {{n(tg('lgridX', 'o'))}}° | {{n(tg('lgridX', 'score'))}} |
| small steps, trained | {{n(tg('lgrid', 's'))}} % | {{n(tg('lgrid', 'o'))}}° | {{n(tg('lgrid', 'score'))}} |
| large steps, random direction | {{n(tg('lgrid3X', 's'))}} % | {{n(tg('lgrid3X', 'o'))}}° | {{n(tg('lgrid3X', 'score'))}} |
| large steps, trained | {{n(tg('lgrid3', 's'))}} % | {{n(tg('lgrid3', 'o'))}}° | {{n(tg('lgrid3', 'score'))}} |
| fixed spread of a recorded module | 6 % | 1° | {{sc('open', 600, 'gcvar')}} |
| fixed spread, three times that | 18 % | 3° | {{sc('open', 600, 'gcvar3')}} |

Spread is how much the cells of one module differ at the end of training. In the trained codes it depends on the step size and on how long training ran, so it is not compared with the recorded values.

- **The cells drift apart, further than by chance.** With small steps the cells of a module end {{n(tgs('lgrid', 'lat_s_sd_ratio')['mean'])}} times as far apart in spacing as in the control, and {{n(tgs('lgrid', 'lat_o_sd_ratio')['mean'])}} times in orientation. With large steps it is {{(n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) + ' times in both') if n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) == n(tgs('lgrid3', 'lat_o_sd_ratio')['mean']) else (n(tgs('lgrid3', 'lat_s_sd_ratio')['mean']) + ' and ' + n(tgs('lgrid3', 'lat_o_sd_ratio')['mean']) + ' times')}}. So training pushes single cells in a direction that lasts. That alone does not show that the spread is useful.
- **The trained codes score far above their controls.** The difference is {{d(tgc('lgrid - lgridX'))}} points with small steps (ahead in {{k(tgc('lgrid - lgridX'))}} agents) and {{d(tgc('lgrid3 - lgrid3X'))}} with large steps ({{k(tgc('lgrid3 - lgrid3X'))}}). Against the regular grid they started as, the trained codes end {{n(tgc('lgrid - gc100')['diff'])}} ± {{n(tgc('lgrid - gc100')['sem'])}} points higher with small steps and {{n(tgc('lgrid3 - gc100')['diff'])}} ± {{n(tgc('lgrid3 - gc100')['sem'])}} with large steps. With large steps the control also ends above the regular grid, by {{n(tgc('lgrid3X - gc100')['diff'])}} ± {{n(tgc('lgrid3X - gc100')['sem'])}}, so random spread of that size helps too. With small steps it makes no clear difference ({{d(tgc('lgridX - gc100'))}}). The leads of the trained codes were still growing over the last 100 million frames.
- **Training does more than add spread.** The control with large steps has more spread on average than the trained code with small steps. It still ends {{n(tgc('lgrid - lgrid3X')['diff'])}} ± {{n(tgc('lgrid - lgrid3X')['sem'])}} points lower.
- **The modules changed too.** {{'Averaged over all 512 cells, the spacing grew in every trained agent.' if tg_all_grew('lgrid') and tg_all_grew('lgrid3') else '??'}} With large steps {{'all four modules grew in every agent' if all(x['pos'] == x['n'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']) else '??'}} (by {{n(min(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} to {{n(max(x['diff'] for x in T['spread']['open']['600']['module_means']['lgrid3']['s']))}} % on average). With small steps {{'the 81 and 115 cm modules grew in every agent' if [x['pos'] == x['n'] for x in T['spread']['open']['600']['module_means']['lgrid']['s']] == [False, False, True, True] else '??'}} (by {{n(T['spread']['open']['600']['module_means']['lgrid']['s'][2]['diff'])}} and {{n(T['spread']['open']['600']['module_means']['lgrid']['s'][3]['diff'])}} %), and the two smaller ones in {{k(T['spread']['open']['600']['module_means']['lgrid']['s'][0]) if k(T['spread']['open']['600']['module_means']['lgrid']['s'][0]) == k(T['spread']['open']['600']['module_means']['lgrid']['s'][1]) else '??'}}. The controls show no such change. So the gain cannot be credited to the spread within a module alone. It may come from which cell gets which change, from the larger spacings, or from a code that changes along with the agent. These runs cannot tell these apart.
- **Against the fixed spread codes.** With small steps there is no clear difference from the fixed code with the recorded spread ({{d(tgc('lgrid - gcvar'))}} points), and the trained code ends {{n(abs(tgc('lgrid - gcvar3')['diff']))}} ± {{n(tgc('lgrid - gcvar3')['sem'])}} below the one with three times the spread. With large steps it ends {{n(tgc('lgrid3 - gcvar')['diff'])}} ± {{n(tgc('lgrid3 - gcvar')['sem'])}} above the first. It ends {{n(abs(tgc('lgrid3 - gcvar3')['diff']))}} ± {{n(tgc('lgrid3 - gcvar3')['sem'])}} below the second, which could be chance. The fixed codes have their spread from the first frame. The trained codes build theirs during the run, and it was still growing at the end (Figure 11).

The next test would train fresh agents on the final code, and on the same code with each cell's two numbers shuffled among the cells of its module. It would show whether it matters which cell gets which change. We have not run it ([details](DETAILS.md#trainable-spacing-and-orientation-added-on-28-november)).

![trained](figures/trained_lattice.png)

*Figure 11. Training each cell's spacing and orientation. Teal: trained. Grey and dashed: the control with steps in random directions. Light: small steps. Dark: steps three times larger. Top: how much the cells of a module differ, during training. Thin lines: single agents. Dotted lines: a recorded module and, for orientation, three times that. Bottom left: score during training. Blue: the fixed codes, darker with more spread. Bottom right: the score of every agent against the spread it reached, spacing and orientation combined. Open circles: controls. Small blue dots: agents with a fixed code. Blue line: their averages.*
<!--END-->

## Do the 10 % shift and the recorded shifts help the LSTM agents in the changed rooms?

LSTM agents with first-person vision were trained from the start in the mix of 21 changed rooms of the room-change study.

**What we found.** No clear difference. After 500 million frames the scores are {{sc('lstm', 500, 'gc100')}} points for grid only, {{sc('lstm', 500, 'u20')}} for 20 cm, {{sc('lstm', 500, 'prop10')}} for 10 % of spacing and {{sc('lstm', 500, 'mec')}} for Ouchi & Fujisawa. Ouchi & Fujisawa is {{n(c('lstm', 500, 'mec - u20')['diff'])}} ± {{n(c('lstm', 500, 'mec - u20')['sem'])}} points ahead of 20 cm, and ahead on average in every group of rooms we tested ([details](DETAILS.md#lstm-agents-in-the-mix-of-changed-rooms)). A lead would have to be {{n(c('lstm', 500, 'mec - u20')['ci95'])}} points to count.

![lstm](figures/lstm_rooms.png)

*Figure {{12 if tg_done() else 11}}. LSTM agents in the mix of 21 changed rooms. Blue: grid-only. Orange: 20 cm. Green: 10 % of spacing. Violet: Ouchi & Fujisawa.{{' Dark blue: spread × 3. Brown: Ouchi & Fujisawa with spread, shear and moved fields.' if has('lstm', 500, 'gcvar3', 'mecreal') else ''}} Left: score during training. Line: average of the 8 agents. Shaded band: how uncertain that average is. Right: score at the end. Dots: single agents. Short line: their average.*

[Details and all statistics](DETAILS.md) · [All tables](RESULTS.md) · [Plan](PLAN.md)
