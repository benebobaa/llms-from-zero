# Maths you need

This page collects the maths the book uses, in the order you meet it. You do not read it front to back. A chapter links to one section at the moment it needs it, and each section stands on its own: a one-sentence point, a short explanation, a worked example you can check by hand, and a snippet you can run.

You need Python and high-school algebra. Nothing here goes beyond that.

## Vectors and the dot product

A vector is a list of numbers, and the dot product multiplies two vectors entry by entry and adds the results into one number.

A vector with `n` entries lives in `n` dimensions; we write its shape as `[n]`. You can add two vectors of the same length entry by entry, and scale a vector by multiplying every entry by one number. The dot product of `a` and `b` (same length) is:

```latex
a \cdot b = a_1 b_1 + a_2 b_2 + \dots + a_n b_n = \sum_{i=1}^{n} a_i b_i
```

The result is a single number, not a vector. It reads as a similarity score. It is large and positive when the vectors point the same way, zero at a right angle, and negative when they point in opposite ways. The *length* of a vector is `√(a · a)`.

This one operation does a lot of work in a language model. A neuron computes `w · x + b`. An embedding is a vector, and two words with similar meanings have embeddings with a large dot product. Attention scores how well a query vector matches a key vector with, again, a dot product.

**Worked example.** Take `a = [1, 2, 3]` and `b = [4, −1, 2]`. Multiply matching entries: `1·4 = 4`, `2·(−1) = −2`, `3·2 = 6`. Add them: `4 − 2 + 6 = 8`. For contrast, `[1, 0] · [0, 1] = 1·0 + 0·1 = 0`: the two arrows are at a right angle.

```python
import numpy as np
a, b = np.array([1, 2, 3]), np.array([4, -1, 2])
print(a @ b, np.array([1, 0]) @ np.array([0, 1]))
```

This prints `8 0`.

Used in: Ch 1.1, Ch 1.2, Ch 2.2, Ch 3.1.

## Matrices and matrix multiplication

A matrix is a grid of numbers, and multiplying two matrices takes every dot product of a row of the first with a column of the second.

A matrix with `m` rows and `n` columns has shape `[m, n]`. To multiply `A` by `B`, the number of columns of `A` must equal the number of rows of `B`. Entry `(i, j)` of the result is the dot product of row `i` of `A` with column `j` of `B`. The shapes follow one rule: the two inner numbers must match, and they disappear:

```latex
[m, n] \times [n, p] \rightarrow [m, p]
```

The order matters: `A × B` is usually not `B × A`, and often only one of the two exists. The cost is easy to count. The result has `m·p` entries. Each is a dot product of length `n`: `n` multiplications and about `n` additions, so `2n` operations. In total, a matrix multiply takes about

```latex
\text{FLOP} = 2 \cdot m \cdot n \cdot p
```

floating-point operations. For two square `n × n` matrices that is the `2n³` of Ch 0.1.

**Worked example.** Let `A = [[1, 2, 3], [4, 5, 6]]` (shape `[2, 3]`) and `B = [[1, 0], [0, 1], [2, 2]]` (shape `[3, 2]`). The inner numbers match (3 and 3), so the result has shape `[2, 2]`. Entry by entry: `1·1 + 2·0 + 3·2 = 7`, `1·0 + 2·1 + 3·2 = 8`, `4·1 + 5·0 + 6·2 = 16`, `4·0 + 5·1 + 6·2 = 17`. So `C = [[7, 8], [16, 17]]`, and the cost is `2·2·3·2 = 24` FLOP.

```python
import numpy as np
A, B = np.array([[1, 2, 3], [4, 5, 6]]), np.array([[1, 0], [0, 1], [2, 2]])
print(A @ B, (A @ B).shape, 2 * 2 * 3 * 2)
```

This prints the matrix `[[7 8] [16 17]]`, the shape `(2, 2)` and `24`.

Used in: Ch 0.1, Ch 1.3, Ch 3.1, Ch 4.1.

## Tensors and shapes

A tensor is an array with any number of axes, and most bugs in model code are a shape that is not the one you thought.

A scalar has no axes, a vector has one (`[n]`), a matrix has two (`[rows, cols]`). Models use more. A batch of token vectors is 3-D: `[batch, seq, d_model]`, meaning `batch` texts, `seq` tokens each, `d_model` numbers per token. Attention splits `d_model` into heads and gives a 4-D tensor `[batch, heads, seq, d_head]`. The **batch dimension** is just an extra leading axis. A matrix multiply works on the last two axes and repeats for every leading index, so one call handles the whole batch.

Three operations change shape:

- **Transpose** swaps two axes: `[seq, d]` becomes `[d, seq]`.
- **`view` / `reshape`** regroups the same numbers into a new shape. The element count must stay the same. One axis may be `-1`, meaning "work it out". `view` needs the data to be contiguous in memory; `reshape` copies when it must.
- **Negative axes** count from the end: `-1` is the last axis, `-2` the one before it. `x.sum(-1)` sums over the last axis whatever the rank, and `k.transpose(-1, -2)` swaps the last two.

**Worked example.** Let `x` have shape `[2, 3, 4]`: 2 texts, 3 tokens, 4 numbers, `2·3·4 = 24` numbers in all. Reshape to `[2, 3, 2, 2]` (4 splits into 2 heads of 2), still 24. Swap axes 1 and 2 to get `[2, 2, 3, 2]`: heads first. Summing `x` over `-1` removes the last axis: `[2, 3]`. And `x × xᵀ` with the last two axes swapped is `[3, 4] × [4, 3] → [3, 3]` for each of the 2 texts: `[2, 3, 3]`.

```python
import numpy as np
x = np.arange(24).reshape(2, 3, 4)
h = x.reshape(2, 3, 2, 2).swapaxes(1, 2)
print(x.shape, h.shape, x.sum(-1).shape, (x @ x.swapaxes(-1, -2)).shape)
```

This prints `(2, 3, 4) (2, 2, 3, 2) (2, 3) (2, 3, 3)`. In PyTorch, `x.reshape`, `x.view`, `x.transpose(-1, -2)` and `x.sum(-1)` behave the same way.

Used in: Ch 1.3, Ch 2.3, Ch 3.1, Ch 5.1, Ch 6.1.

## Exponents and logarithms

`exp` turns addition into multiplication, the logarithm turns it back, and logs let us add tiny probabilities instead of multiplying them into nothing.

The number `e ≈ 2.718` is the base of the natural exponential `exp(x) = eˣ`. It is always positive, `exp(0) = 1`, and it grows fast: `e¹ = 2.72`, `e⁵ = 148`, `e¹⁰ = 22,026`. A negative exponent is a reciprocal: `e⁻ˣ = 1 / eˣ`. The **natural logarithm** `ln` (written `log` in this book and in Python's `math.log`) is the inverse: `ln(eˣ) = x`. The logarithm in base 2, `log2`, asks "how many times do I double to reach this?": `log2(8) = 3`. Converting between them: `log2(x) = ln(x) / ln 2`, and `ln 2 = 0.693`. The rules:

```latex
e^{a+b} = e^a e^b \qquad \ln(ab) = \ln a + \ln b \qquad \ln(a^k) = k \ln a \qquad \ln\frac{a}{b} = \ln a - \ln b
```

**Why logs of tiny probabilities.** The probability of a whole text is the product of the probability of each token. A 200-token text whose tokens each have probability 0.01 has probability `0.01²⁰⁰ = 10⁻⁴⁰⁰`. That is smaller than the smallest normal number a 64-bit float can store (about `10⁻³⁰⁸`; even the special tiny "subnormal" values of Ch 5.1 stop near `10⁻³²⁴`), so the computer stores `0`. For 32-bit floats the normal limit is only about `10⁻³⁸`. The sum of logs has no such problem.

**Worked example.** `ln 2 = 0.693` and `ln 3 = 1.099`, so `ln 2 + ln 3 = 1.792`. And `ln 6 = 1.792`: the log of a product is the sum of the logs. For the text above: `ln(0.01) = −4.605`, and `200 × (−4.605) = −921.0`, a perfectly ordinary number.

```python
import math
print(round(math.log(2) + math.log(3), 4), round(math.log(6), 4))
print(0.01 ** 200, 200 * math.log(0.01))
```

This prints `1.7918 1.7918` and then `0.0 -921.0340371976182`.

Used in: Ch 1.1, Ch 2.3, Ch 5.2, Ch 7.3.

## Derivatives and the chain rule

The derivative is a function's slope, the output change per small nudge of the input, and the chain rule multiplies slopes along a chain of steps.

If `y = f(x)`, the derivative `dy/dx` is the change in `y` per unit change in `x`, measured with a very small nudge. For `y = x²` at `x = 3`: nudge `x` to `3.01` and `y` goes from `9` to `9.0601`, a change of `0.0601` for a nudge of `0.01`. The slope is about `6`, and the rule `d(xⁿ)/dx = n·xⁿ⁻¹` gives exactly `2·3 = 6`. A positive slope means the output rises as the input rises; a negative slope means it falls. Training uses this to decide which way to change each weight.

When one step feeds the next, `x → u → y`, the slopes multiply:

```latex
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
```

When a function has several inputs, a **partial derivative** `∂f/∂a` is the slope with respect to `a` alone, holding the others fixed. The list of all partial derivatives is the *gradient*.

**Worked example (chain rule).** Let `u = 3x − 2` and `y = u²`, at `x = 2`. Forward: `u = 4`, `y = 16`. Local slopes: `du/dx = 3` and `dy/du = 2u = 8`. So `dy/dx = 8 · 3 = 24`. Check by nudging: at `x = 2.01`, `u = 4.03` and `y = 16.2409`, a change of `0.2409` for `0.01`, close to `24 × 0.01`.

**Worked example (partial).** Let `f(a, b) = a²b` at `a = 3, b = 2`. Then `∂f/∂a = 2ab = 12` and `∂f/∂b = a² = 9`.

```python
f = lambda x: (3 * x - 2) ** 2
h = 1e-6
print((f(2 + h) - f(2 - h)) / (2 * h))
```

This prints `23.99999999891378`, very close to `24`. The small gap comes from the nudge `h` and from rounding.

Used in: Ch 1.2, Ch 1.3.

## Probability and averages

A distribution gives each outcome a probability, all adding up to 1; the expected value is the probability-weighted average, and sampling draws outcomes by those probabilities.

Suppose the model must pick the next token and its choices have probabilities. They must be at least 0 and sum to exactly 1, because one of them will happen. A model's softmax output (Ch 2.3) is such a distribution over the whole vocabulary. The **expected value** of a number `v` that depends on the outcome is:

```latex
E[v] = \sum_i p_i \, v_i
```

It is not a value you will ever see in a single draw; it is what the average of many draws approaches. **Sampling** means drawing one outcome at random, each with its probability. A simple way: draw a random number `u` between 0 and 1, add up the probabilities in order, and stop at the first outcome whose running total passes `u`.

**Worked example.** Three possible next tokens: `" time"` (5 characters) with probability 0.7, `" day"` (4 characters) with 0.2, `" sunny"` (6 characters) with 0.1. Check: `0.7 + 0.2 + 0.1 = 1`. Expected length: `0.7·5 + 0.2·4 + 0.1·6 = 3.5 + 0.8 + 0.6 = 4.9` characters. Running totals are `0.7, 0.9, 1.0`; if `u = 0.85`, the first total above it is `0.9`, so we draw `" day"`. After many draws the average length settles near 4.9.

```python
import random
p, v = [0.7, 0.2, 0.1], [5, 4, 6]
draws = random.choices(v, weights=p, k=100000)
print(round(sum(a * b for a, b in zip(p, v)), 3), sum(draws) / len(draws))
```

The first number is `4.9` and the second is close to it, for example `4.90148`; it changes from run to run.

Used in: Ch 2.3, Ch 3.3, Ch 6.3.

## Variance and standard deviation

Variance measures how far a random number typically strays from its average, and for independent terms the variances add.

Take a random number `X` with average `μ`. Its **variance** is the average squared distance from `μ`, and its **standard deviation** is the square root of that, in the original units:

```latex
\mathrm{Var}(X) = E\big[(X - \mu)^2\big], \qquad \mathrm{std}(X) = \sqrt{\mathrm{Var}(X)}
```

Two rules matter. First, dividing `X` by a constant `c` divides the variance by `c²`. Second, for **independent** `X` and `Y`, `Var(X + Y) = Var(X) + Var(Y)`. The reason: `(X + Y)²` expands to `X² + 2XY + Y²`. For independent numbers with average 0, the cross term `XY` averages `0 × 0 = 0`, so it vanishes.

Now let each term `R` be `+1` or `−1` with probability one half each. Its average is `0`, and its variance is `E[R²] = 1`, because `R²` is always `1`. So the sum of `d` independent such terms has variance `d` and standard deviation `√d`. Ch 3.1 relies on this step. A dot product of length `d_k` is a sum of `d_k` such terms, so its spread grows as `√d_k`. Dividing by `√d_k` brings the variance back to 1.

**Worked example (`d = 2`).** The sum `S = R₁ + R₂` has four equally likely outcomes: `(+1,+1) → 2`, `(+1,−1) → 0`, `(−1,+1) → 0`, `(−1,−1) → −2`. Average: `(2 + 0 + 0 − 2) / 4 = 0`. Variance: `(4 + 0 + 0 + 4) / 4 = 2`, which is `d`. Standard deviation: `√2 = 1.41`.

```python
import itertools, statistics
for d in (2, 4):
    print(d, statistics.pvariance([sum(t) for t in itertools.product([1, -1], repeat=d)]))
```

This prints `2 2` and `4 4` (`pvariance` is the variance over all outcomes).

Used in: Ch 3.1, Ch 3.2.

## Percentiles

The p-th percentile is the value that p % of your measurements do not exceed, so p50 describes the typical case and p99 describes the slow tail.

Sort the measurements from smallest to largest. The **median**, or p50, is the middle one. The **nearest-rank** method gives any percentile directly: with `n` measurements, take the one at position `⌈p/100 × n⌉` in the sorted list, counting from 1. The answer is always a value that was really measured. Tools differ in this last step: some take position `⌈p/100 × n⌉`, some round `p/100 × (n − 1)` to the nearest position counting from 0 (Lab 7.1 does this), and some interpolate between two neighbours. With many measurements they agree; with few, check which one a report used. Servers report p50, p95 and p99 because an average hides the slow requests that users notice.

**Why p99 needs many samples.** The top 1 % of 50 measurements is half a measurement, so p99 is simply the largest one. With 100 measurements it is the second largest. Until you have several hundred, one unlucky request decides the number, and running the test again moves it a lot. Ch 7.1 shows a 53-request run where p99 is the second largest value, almost the maximum. p50 is far steadier: it settles with far fewer samples.

**Worked example.** Ten latencies in milliseconds: `12, 15, 11, 14, 90, 13, 16, 12, 18, 250`. Sorted: `11, 12, 12, 13, 14, 15, 16, 18, 90, 250`. p50: position `⌈0.50 × 10⌉ = 5`, value `14`. p95: position `⌈9.5⌉ = 10`, value `250`. p99: position `⌈9.9⌉ = 10`, value `250`. The mean is `451 / 10 = 45.1`: more than three times the median, and still far from the slow requests.

```python
import math
x = sorted([12, 15, 11, 14, 90, 13, 16, 12, 18, 250])
pct = lambda p: x[math.ceil(p / 100 * len(x)) - 1]
print(pct(50), pct(95), pct(99), sum(x) / len(x))
```

This prints `14 250 250 45.1`.

Used in: Ch 6.2, Ch 7.1, Ch 7.3.

## Powers of two and bytes

A bit is one 0 or 1, a byte is 8 bits, and memory sizes use two systems: powers of ten (GB) and powers of two (GiB).

Computers count in powers of two, because a bit has two states. `2¹⁰ = 1,024`, `2²⁰ = 1,048,576`, `2³⁰ = 1,073,741,824`. The decimal prefixes are powers of ten: `1 KB = 10³` bytes, `1 MB = 10⁶`, `1 GB = 10⁹`. The binary prefixes use the extra *i* and powers of two: `1 KiB = 2¹⁰`, `1 MiB = 2²⁰`, `1 GiB = 2³⁰` bytes. A GiB is about 7.4 % bigger than a GB, and the gap grows with each step up. This book uses `1 GB = 10⁹` bytes for sizes and says GiB when a tool reports it that way (many GPU tools do).

How many bytes per number? 32-bit float: 4 bytes. 16-bit float: 2. 8-bit integer: 1. A 4-bit weight: half a byte. So a model's weight file is parameters × bytes per parameter.

**Scientific notation** keeps big and small numbers readable: `7 × 10⁹` is seven billion, `1.2 × 10⁻³⁸` is a very small number. Python and PyTorch print it as `7e9` and `1.2e-38`.

**Worked example.** A 7-billion-parameter model in 16-bit: `7 × 10⁹ × 2 = 14 × 10⁹` bytes `= 14 GB`. In GiB: `14 × 10⁹ / 1,073,741,824 = 13.04 GiB`. The same bytes, two numbers; the GiB figure is smaller because a GiB is bigger.

```python
params = 7e9
print(params * 2 / 1e9, params * 2 / 2**30, 2**30)
```

This prints `14.0 13.0385160446167 1073741824`.

Used in: Ch 0.1, Ch 4.1, Ch 5.1, Ch 6.1, Ch 7.1.
