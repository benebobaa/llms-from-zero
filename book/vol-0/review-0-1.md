# Review 0.1 · From Silicon to a Chat Reply

Answer in writing, in your own words. Hints are below each question; answers are in the Instructor Companion, not here. Questions marked **(lab)** need your Lab 0.1 notebook.

## Questions

**1. Concept.** Put these in the order they happen when a model generates one token, and say in one line what each does: softmax, embedding lookup, tokenization, sampling, transformer blocks, logits.

> Hint: start from your text and end with one new token.

**2. Concept.** A friend says: "The model looks up the answer in the data it was trained on." Using what is actually stored in a trained model, explain what is wrong with that picture.

> Hint: what is in the weights file, and what is not?

**3. Read this diagram.** In the measured matrix-multiply chart in Ch 0.1, find the size `n` where the RTX 3060 (32-bit) line crosses above the PC's CPU line. Why is the GPU behind before that point?

> Hint: what fixed cost does every GPU operation pay, whatever its size?

**4. Trace (lab).** From your own results CSV, compute how many times faster your fastest processor is than your CPU at `n = 4096`. Then compare with a classmate who used a different machine, or with the book's numbers. Which differences surprised you?

> Hint: divide the GFLOP/s values. On an Apple-silicon Mac the CPU is unusually fast at this job; look up "Apple AMX" if you want to know why.

**5. Debug (lab).** In failure playground 8a, the "measured" speed was impossible. Explain what the stopwatch really measured, and why the final `sync(dev)` line still took time.

> Hint: on a GPU, `a @ b` returns before the multiplication has finished. Where does the work wait?

**6. Debug (lab).** The out-of-memory error in 8b mentions GiB, but the notebook printed your GPU's memory in GB. Convert one into the other and check that they describe the same card. Then find the largest `n` that fits for one multiply of two `n × n` float32 matrices on your GPU.

> Hint: 1 GiB = 2³⁰ bytes, 1 GB = 10⁹ bytes. A float32 is 4 bytes, and a multiply needs room for three matrices.

**7. Design.** Using the memory hierarchy in Ch 0.1, estimate the highest possible decode speed (tokens per second, one user) for a 1-billion-parameter model in 16-bit on an RTX 3060. Then for the same model on an H100. What does the estimate ignore?

> Hint: one token reads every weight once. Bytes divided by bytes-per-second gives seconds per token.

## Checkable lab outputs

- Your notebook ran every cell and saved `lab-0-1-results.csv` with one row per (device, dtype, size).
- On a GPU, the 16-bit rows at `n = 4096` are faster than the 32-bit rows.
- The model-size table prints 14.0 GB for a 7-billion-parameter model in 16-bit.
