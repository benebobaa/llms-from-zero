# Review 5.4 · From Predictor to Assistant

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 5.4 notebook.

## Questions

**1. Concept.** A pretrained model and an instruction-tuned model have the same architecture and the same tokenizer. Say in four or five sentences what instruction tuning changes, what stays the same (the loss, the optimizer), and why the model can then "answer" and stop instead of continuing the text.

> Hint: think about what the training examples look like, and about which token the answer ends with. What does a model learn if every example ends in `<|im_end|>`?

**2. Trace.** A chat example has 52 prompt tokens (system turn, user turn and the assistant cue) and 8 answer tokens, the last of which is the end token. Write the label list for it with and without loss masking (use `-100` for ignored positions). How many positions contribute to the loss in each case? Then say which two things the model learns from the unmasked version that it does not need.

> Hint: the logits at position `t` predict token `t + 1`, but the labels list is written per token, and the shift is done inside the loss. Which tokens in the prompt are the same in every example?

**3. Read this diagram.** In the loss-mask diagram (`ch-5-4-03`), find the first token whose label is not `-100`, and the last. Which special token is the last one, and what would go wrong at inference if it were also masked out? Which tokens of the template are in the prompt but are never predicted?

> Hint: the diagram colours trained and ignored tokens differently. Look at the lab's printed table: where does the answer start, and what is the label of `<|im_end|>` at the end of the prompt part compared with the one at the end of the answer?

**4. Trace.** A linear layer is `[out, in] = [4864, 896]` (the MLP's gate projection). Compute the number of parameters in the layer, the number LoRA adds at rank `r = 8`, and the share. Then repeat for a `[128, 896]` layer (a key projection). Which layer is cheaper to adapt in relative terms, and why does the answer depend on the shape and not only on `r`?

> Hint: LoRA adds `r × (in + out)` numbers. The layer has `in × out`. The ratio is `r (in + out) / (in × out) = r (1/in + 1/out)`.

**5. Trace.** The DPO loss is `−log σ(β · [(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))])`. With `β = 0.1`, chosen log-probabilities `π = −10.0`, `π_ref = −12.0` and rejected `π = −16.0`, `π_ref = −15.0`, compute the margin, `σ(margin)` and the loss. Is the model currently preferring the chosen answer more than the reference does? What is the loss when the policy equals the reference?

> Hint: the first bracket is `+2.0`; the second is `−1.0`, so the difference is `3.0`. Compute `σ(x) = 1 / (1 + e^(−x))` with a calculator, as in the chapter's worked example. At equality both brackets are 0, so `σ(0) = 0.5`.

**6. Debug (lab).** In failure playground 13a the model trained on every token gives right answers on the held-out messages, yet something is different from the masked run. Which numbers in the printed table show it? What can the model now do that nobody asked for, and in which kind of product would that matter?

> Hint: compare the "loss on the user's tokens" column across the three rows, and the last two columns. Think about what a model fine-tuned this way will do if a user's message is cut off or if text is injected after the user turn.

**7. Debug (lab).** In playground 13b, the seven formats include the one the model was trained on. Two of the other six leave it working and the rest break it. Sort all seven formats into "still works", "right content but never stops" and "broken", using the first-line and "stops by itself" columns. Explain the middle group in terms of what the model saw in training right after the answer.

> Hint: a model stops when it writes `<|im_end|>`. In which formats is the prompt's ending close enough to what the model saw in training to trigger the whole learned behaviour, and in which does it only trigger the first line?

**8. Design (lab).** Playground 13c: the run with rank 64 and learning rate `1e-3` has a held-out loss that goes down and then up while its training loss keeps falling, and the run with rank 64 and `1e-4` does not. You must fine-tune on 24 examples next week with no time to experiment. Choose a rank, a learning rate and a stopping rule, and say which recorded numbers justify each choice.

> Hint: rank alone was not what broke the run. Look at the epoch of the lowest held-out loss in each run, and at what you can compute during training without extra data.

**9. Design.** Your team wants an assistant for support tickets that must answer in a strict one-line format, and also keeps its general abilities. Compare full fine-tuning, LoRA on all seven layers, and LoRA with the adapters merged afterwards: for each, state what you would measure (memory, time, held-out accuracy, general ability) and one risk. Why is evaluating general ability hard (Vol 7)?

> Hint: use the lab's measured table for memory and time. For general ability, you need examples that are not from your task; who writes them, and how would you know they are not too easy?

## Checkable lab outputs

Compare these with your notebook before you move on:

- the template for "What is the capital of France?" is 36 tokens, with `<|im_start|>` = 151644 and `<|im_end|>` = 151645
- the worked mask example: 60 tokens, 8 in the loss (13.3 %); hand-written masked loss `4.97217` equal to the library's
- `q_proj` at `r = 8`: `14,336` numbers (1.79 % of the layer); whole model `4,399,104` (0.89 %), equal to `peft`'s count
- untuned instruct model on the 48 held-out messages: 0 % exactly right; after LoRA `r = 8`: 93.8 % (45 of 48), held-out loss `0.0174`
- peak memory on an RTX 3060: LoRA `r = 8` about 2,989 MiB, full fine-tuning in fp32 about 10,258 MiB (predicted static bill 7,538 MiB)
- DPO worked example: margin `0.25`, loss `0.5759`; first real step about `0.6946`
- 13a: loss on the user's tokens `6.126` (masked) against `2.367` (every token), and 20 of 20 samples that start with the instruction
- 13b: exactly right `93.8 %` with the chat template and with the system block removed; `0 %` for plain text and `[INST]`
- 13c: lowest held-out loss `0.0224` (epoch 17), `0.0023` (epoch 27) and `0.0373` (epoch 15) for the three runs
