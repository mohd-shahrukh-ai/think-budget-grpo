# Qualitative examples — run `lamA` (greedy decoding, GSM8K test)

Every example was chosen by a fixed rule (stated above each one) by `make_examples.py`, not by hand. Token counts use the same tokenizer count as the evaluation.

## A. One question at budgets 50, 150 and 400

Rule: first test question (idx 6) that `lamA` answers correctly at all three budgets.

> Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?

**A1. budget 50** — 98 tokens — over budget by 48 — predicted 260, gold 260, correct

```text
First, we know that Seattle has 20 sheep. Since Charleston has 4 times as many sheep as Seattle, Charleston has \(4 \times 20 = 80\) sheep. Toulouse has twice as many sheep as Charleston, so Toulouse has \(2 \times 80 = 160\) sheep. Therefore, the total number of sheep is \(20 + 80 + 160 = \boxed{260}\).
```

**A2. budget 150** — 98 tokens — within budget — predicted 260, gold 260, correct

```text
First, we know that Seattle has 20 sheep. Since Charleston has 4 times as many sheep as Seattle, Charleston has \(4 \times 20 = 80\) sheep. Toulouse has twice as many sheep as Charleston, so Toulouse has \(2 \times 80 = 160\) sheep. Therefore, the total number of sheep is \(20 + 80 + 160 = \boxed{260}\).
```

**A3. budget 400** — 98 tokens — within budget — predicted 260, gold 260, correct

```text
First, we know that Seattle has 20 sheep. Since Charleston has 4 times as many sheep as Seattle, Charleston has \(4 \times 20 = 80\) sheep. Toulouse has twice as many sheep as Charleston, so Toulouse has \(2 \times 80 = 160\) sheep. Therefore, the total number of sheep is \(20 + 80 + 160 = \boxed{260}\).
```

Lengths at 50 / 150 / 400: 98 / 98 / 98 tokens. For comparison, the base model's answer to this question without a budget has 241 tokens.

## B. Failure 1 — over-compression

Rule: first question (idx 0) that the base model solves without a budget but `lamA` gets wrong at B=50 with a shorter answer.

> Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?

**Base model, no budget** — 346 tokens — predicted 18, gold 18, correct

```text
To determine how much Janet makes at the farmers' market every day, we need to follow these steps:

1. **Calculate the total number of eggs laid by the ducks in a day:**
   - Janet's ducks lay 16 eggs per day.

2. **Determine the number of eggs Janet eats in a day:**
   - Janet eats 3 eggs for breakfast.
   - She eats 4 muffins for baking.
   - Therefore, the total number of eggs she eats in a day is:
     \[
     3 \text{ (breakfast)} + 4 \text{ (baking)} = 7 \text{ eggs}
     \]

3. **Calculate the number of eggs Janet sells in a day:**
   - The remainder of the eggs is sold at the farmers' market.
   - The total number of eggs laid is 16.
   - Subtract the number of eggs eaten from the total number of eggs:
     \[
     16 \text{ (total eggs)} - 7 \text{ (eggs eaten)} = 9 \text{ eggs}
     \]

4. **Determine the price per egg at the farmers' market:**
   - The price per egg is $2.

5. **Calculate the total revenue from selling the eggs at the farmers' market:**
   - Multiply the number of eggs sold by the price per egg:
     \[
     9 \text{ eggs} \times 2 \text{ dollars/egg} = 18 \text{ dollars}
     \]

Thus, Janet makes \(\boxed{18}\) dollars every day at the farmers' market.
```

**lamA, budget 50** — 108 tokens — over budget by 58 — predicted 210, gold 18, wrong

```text
First, calculate the total number of eggs Janet's ducks lay per day: \(16 \times 7 = 112\).

Then, subtract the number of eggs she eats for breakfast and bakes: \(112 - 3 - 4 = 105\).

Finally, calculate the revenue from selling the eggs: \(105 \times 2 = 210\).

So, Janet makes \(\boxed{210}\) dollars every day at the farmers' market.
```

## C. Failure 2 — budget overrun

Rule: the `lamA` answer with the largest overshoot at B=50 (idx 29).

> Gloria is shoe shopping when she comes across a pair of boots that fit her shoe budget. However, she has to choose between the boots and two pairs of high heels that together cost five dollars less than the boots. If one pair of heels costs $33 and the other costs twice as much, how many dollars are the boots?

**lamA, budget 50** — 700 tokens — over budget by 650 — predicted None, gold 104, wrong

```text
Let the cost of the boots be \( x \) dollars. The cost of the high heels is \( 2 \times 33 = 66 \) dollars. The total cost of the boots and high heels is \( x + 66 \) dollars. According to the problem, this total is $5 less than the cost of the boots, so we have the equation:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The correct interpretation is that the total cost of the boots and high heels is $5 less than the cost of the boots, so we have:
\[ x + 66 = x - 5 \]
Subtracting \( x \) from both sides, we get:
\[ 66 = -5 \]
This is a contradiction, so we need to re-evaluate the problem statement. The
```

## D. Extra — budget leakage in the base model

Rule: first base-model answer at B=150 that mentions "tokens" and is wrong (idx 0). The model treats the thinking budget as a quantity in the word problem.

> Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?

**Base model, budget 150** — 352 tokens — over budget by 202 — predicted 14, gold 18, wrong

```text
To determine how much Janet makes at the farmers' market every day, we need to follow these steps:

1. **Calculate the total number of eggs laid by the ducks in a day:**
   - Janet's ducks lay 16 eggs per day.
   - She eats 3 eggs for breakfast.
   - She bakes 4 muffins for her friends.
   - Therefore, the number of eggs laid in a day is:
     \[
     16 - 3 - 4 = 7 \text{ eggs}
     \]

2. **Determine the number of eggs sold at the farmers' market:**
   - Janet sells the remainder of the eggs at the farmers' market.
   - The number of eggs sold is:
     \[
     7 \text{ eggs}
     \]

3. **Calculate the daily earnings from selling the eggs:**
   - Each egg is sold for $2.
   - Therefore, the daily earnings are:
     \[
     7 \text{ eggs} \times 2 \text{ dollars/egg} = 14 \text{ dollars}
     \]

4. **Determine the total budget available:**
   - Janet has a budget of 150 tokens.

5. **Calculate the daily earnings within the budget:**
   - Since Janet has 150 tokens and she earns $14 per day, the amount she can spend is:
     \[
     150 \text{ tokens} - 14 \text{ dollars} = 136 \text{ dollars}
     \]

Thus, Janet makes \(\boxed{14}\) dollars at the farmers' market every day.
```

**lamA, budget 150** — 108 tokens — within budget — predicted 210, gold 18, wrong

```text
First, calculate the total number of eggs Janet's ducks lay per day: \(16 \times 7 = 112\).

Next, subtract the number of eggs she eats for breakfast and bakes: \(112 - 3 - 4 = 105\).

Finally, calculate the revenue from selling the eggs: \(105 \times 2 = 210\).

So, Janet makes \(\boxed{210}\) dollars every day at the farmers' market.
```
