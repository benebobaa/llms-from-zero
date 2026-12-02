# Review 3.4 · What Did the Model Learn?

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 3.4 notebook.

## Questions

**1. Concept.** A colleague shows you a picture of one attention head on one story and says "this is the head that tracks names". Name three things you would ask for before believing it, and say what each would rule out.

> Hint: think of other examples, a number that summarises many windows, and an intervention that removes the head. Which of them can show that the head matters to the model?

**2. Trace.** In the text `Tim kicked the ball. Later, Tim ...`, an induction circuit predicts the word after the second `Tim`. List, in order, what each of the two heads does and which positions are involved. What would you expect each head's attention pattern to look like on this text?

> Hint: the early head attends to the previous token and writes a note at each position; the later head's query asks for the position whose note matches the current token. Where does the later head end up looking, and what does it copy?

**3. Read this diagram.** In the chart of loss per position on 64 random tokens written twice, find the loss on the first copy and the average on the second copy, and say how far each is from `log V = 9.854`. Does the chart show the sharp drop that a strong copying circuit would give? What would the line look like for a model that copied perfectly?

> Hint: the first-copy loss is above `log V`. Compare the size of the drop with the size of the loss itself, not with zero.

**4. Read this diagram.** In the chart of probe accuracy by layer, read the "inside a quote" accuracy at the embedding and after block 3, and the token-only baseline. What does each number say about where the information comes from? Why is the shuffled-label line the right thing to put in the chart?

> Hint: a probe at the embedding sees a token and its position, nothing more. A baseline that sees only the token tells you how much of the accuracy is "just the token". The lab's baseline is fitted on a few thousand positions: would a baseline fitted on all training stories be higher or lower, and what would that do to your reading of the embedding?

**5. Debug (lab).** In playground 9a a probe with 100 training examples reaches train accuracy `1.000` on random labels. Explain why a linear map on 128 numbers can do that, and say which column of the table you would quote in a report and why. Then explain why the small network reaches high train accuracy on random labels even with thousands of examples.

> Hint: how many examples can a linear classifier with 128 weights separate whatever the labels are? What do the test-accuracy columns of the real and the shuffled labels say together?

**6. Debug (lab).** In playground 9c, the head with the flattest attention pattern costs the most when removed, and the head with the largest name score costs little. A colleague concludes that "the model does not use names". Which parts of that conclusion does the table support, which does it not, and what would you measure to find out what the flat head does?

> Hint: a loss rise shows dependence, not content. What does mean-ablation keep that zero-ablation does not? The lab's mean is one vector for all positions: what would change if you averaged separately for each position, and what would a small loss rise after that tell you about what the flat head provides? (The chapter reports that rerun.)

**7. Design.** You want to know whether this model tracks who is speaking inside a quotation. Design a probe experiment: the label, how you would produce it automatically, how you split the data, the two baselines, and what result would make you say "the model does not represent this" versus "the model represents it". Say what it still would not prove.

> Hint: use the structure of the probes in the lab and split by story. Think about what the token-only baseline can already do, and about the difference between a probe that can read a property and a model that uses it.

**8. Design (lab).** The induction test on this model shows a small drop with controls. List three different explanations for why the drop is small (for example: the data, the model size, the test), say which measurement in the notebook would separate two of them, and what you would train to test the third.

> Hint: the notebook has natural-text and frequency-weighted versions of the test; what does a difference between them say about the test being out of distribution? For the third, what would you change in Lab 3.3's training run? A fourth explanation is the training budget: the model saw `131,072,000` tokens at one checkpoint, and induction heads form during training (Olsson et al.), so a single checkpoint cannot say whether this model is before or after that point.

## Checkable lab outputs

Compare these with your notebook before you move on:

- validation loss on the 256 evaluation windows `2.0392`; `L1H2` previous-token score `0.397`
- repeated uniform random tokens: `12.598` on the first copy, `12.156` on the second; the control with a fresh second half `12.570`, `12.270`
- the largest single-head rise in loss when zeroed: `L0H2`, `+0.940`
- probe "inside a quote" after block 3: `0.968`; shuffled labels `0.499`; token-only `0.726` (the lab's small-sample baseline; `0.754` when fitted on all training stories)
- logit lens loss after block 1 and block 4: `6.793` and `2.039`
