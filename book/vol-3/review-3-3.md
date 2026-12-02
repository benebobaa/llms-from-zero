# Review 3.3 · A Tiny GPT

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 3.3 notebook.

## Questions

**1. Concept.** The output layer of the model reuses the token embedding table, transposed. What shape does each of the two roles need, what does a single row of the table mean in each role, and why is sharing a sensible thing to try? In this model the shared table is about three quarters of all weights: what does that say about where a small model keeps its capacity?

> Hint: write the two shapes (`[V, d]` in, `[d, V]` out) and ask what the output layer computes for one token: a dot product between the final vector and each row. What would a trained model want those rows to be close to?

**2. Trace.** A window of six tokens `t1 t2 t3 t4 t5 t6` is cut from the data. Write the input and the target sequence the training loop builds from it (`T = 5`), and for each of the five positions say which tokens the prediction is allowed to use. Then compute how many training examples one step contains for `B = 64` and `T = 256`, and how many of the `T` predictions in a window are made with fewer than 10 tokens of context.

> Hint: the input is the window without its last token, the target the window without its first. Position `i` of the output may depend on inputs `1 … i` only: that is what the causal mask enforces.

**3. Concept.** The step-zero loss of an untrained model is close to `log V`. Explain where this number comes from and what a step-zero loss of `0.0`, or of `50`, would tell you about the code. Then explain why the loss of a model that predicts from token frequency alone (the unigram loss) is a more honest reference line than `log V` once training has started.

> Hint: what are the output probabilities of a model whose logits are all nearly equal? And what does a model that ignores its context still know?

**4. Trace.** Count the weights of a model with `n_layer = 4`, `d = 64`, `T = 256` and `V = 19,040`, tied output layer. Use the per-block formula from Ch 3.2 and show the four parts separately. Which part is the biggest, and by what factor does the whole model shrink compared with the reference model (`d = 128`)?

> Hint: the parts are the token embedding `V × d`, the position embedding `T × d`, `n_layer` blocks of `12d² + 13d`, and the final LayerNorm `2d`. Only the block part grows with the square of `d`.

**5. Read this diagram.** In the learning-rate schedule diagram (the one with the warm-up and the cosine), find the step at which the rate is highest and the rate used by the last update (step 7,999; the training log prints `0` at step 8,000 because no update follows it), and say what fraction of the peak that rate is. Then use the formula in the chapter to compute the rate at step 1,000 of the reference run, and say whether it is closer to the peak or to the final value.

> Hint: after warm-up, `p = (s − 200) / 7,800` and the rate is `max_lr × (0.1 + 0.9 × ½ (1 + cos πp))`. At `p = 0` the bracket is 1; at `p = 1` it is 0.1.

**6. Read this diagram.** In the chart of training and validation loss of the reference run, read the loss at step 500 and at step 8,000 for both curves. Where do the two curves lie closest, where do they separate, and what does the size of the gap at the end tell you about whether the model fits its training stories better than new ones, and is that the same as memorising them? Which two horizontal reference lines are drawn, and what does each one mean?

> Hint: the notebook's table also reports the standard error of the estimates. A gap smaller than a few standard errors is not evidence of anything; compare the gap with the error bars you computed in the lab.

**7. Debug (lab).** In failure playground 10a the learning rate is 10 and 100 times too high and nothing crashes. Use `failure-lr.csv` to say what the loss at step 200 is for each run, which run is closest to the unigram loss, and what that says about what the model has learned. Does gradient clipping rescue the run with the 100 times rate? (Compare `failure-lr.csv` with `failure-lr-m1cpu.csv`: each has one seed per run.) Would you have noticed the problem in a real run if you only looked at the loss at step 50?

> Hint: compare each run's final value with the healthy run's, and with the unigram loss printed above the playground. Then compare how much each curve still falls between step 150 and step 200: all of them are still falling, so the question is how far behind the healthy run each one is, not whether it has stopped.

**8. Debug (lab).** In 10b the "validation" loss on the training slice keeps falling, while the loss on unseen stories has a minimum and then rises. Find the step of the minimum in `failure-same-data.csv`, say what the model is doing after it, and propose two changes to the training setup that would delay it (one about the data, one about the model).

> Hint: the model has more than 3 million weights and the slice is about 50,000 tokens. What does a model with more capacity than data do with the data? What do dropout and more stories each change?

## Checkable lab outputs

Compare these with your notebook before you move on (the quick setting changes only the numbers marked *reference*):

- vocabulary used `V = 19,040`, `log V = 9.8543`; training tokens `28,302,567`, validation tokens `573,450`
- parameter count `3,263,232`, equal to the formula `V·d + T·d + L·(12d² + 13d) + 2d`; the token embedding is `74.7 %` of it
- the library attention and the hand-written attention differ by less than `1e-6`; changing token 100 changes no logit before position 100
- loss at step 0 on the 256 fixed training windows: `9.8723` (within `0.1` of `log V`)
- reference run (RTX 3060): train `2.02`, validation `2.05` at step 8,000 on the 256 windows; validation `2.0653` on all `2,240` windows; unigram loss `6.0062`
- reference run: about `332,000` tokens per second on the RTX 3060 in bfloat16 with batch 64
- learning rate at step 0, 199, 4,000 and 7,999: `1.0e-05`, `2.0e-03`, `1.136e-03`, `2.0e-04`
- playground 10a at step 200: healthy `4.47`, 100 times the rate `5.83` (the unigram loss is `6.0062`)
- playground 10b: the loss on unseen stories is lowest at step `200` (`4.67`) and ends at `4.74`, while the loss on the training slice ends at `2.88`
- playground 10c: one forward pass has autograd save `22.1` MB for backward (about `12.9` MB of it the weights, `9.2` MB activations) and `0.0` MB under `no_grad`; with dropout `0.2` the same input gives outputs that differ in train mode and are identical in eval mode
