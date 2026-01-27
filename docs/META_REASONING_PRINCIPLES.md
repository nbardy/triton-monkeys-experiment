# Meta-Reasoning Principles: How to Think About Thinking

**Date:** 2026-01-27
**Scope:** Domain-independent principles for reasoning under uncertainty

---

## Preamble: What This Document Is

This is not about Triton kernels or GPU optimization. This is about the structure of reasoning itself—principles that apply whether you're debugging code, designing systems, making decisions, or exploring any complex problem space.

The kernel optimization work revealed these patterns, but they are not about kernels. They are about how minds (human or AI) navigate uncertainty.

---

## Part I: The Relationship Between Models and Reality

### Principle 1: The Map Is Not the Territory

**Statement:** Your mental model of a system is not the system itself. All models are lossy compressions that discard information deemed "irrelevant."

**Implication:** When your model predicts X and reality shows Y, the model is wrong—not reality. The "irrelevant" information you discarded was actually relevant.

**Corollary:** Mathematical equivalence does not imply operational equivalence. Two descriptions of "the same thing" can behave differently because they differ in ways your model doesn't capture (e.g., floating point rounding order).

**Practice:** When model and reality diverge, ask: "What did my model assume away that actually matters?"

### Principle 2: Priors Are Compressed Experience, Not Laws

**Statement:** Past learnings are statistical regularities from previous contexts, not universal truths. They deserve weight proportional to how similar the current context is to the contexts that generated them.

**Implication:** A principle that worked in context A may fail in context B. The more B differs from A, the less the principle should be trusted.

**Corollary:** Principles without context tags are dangerous. "Avoid X" is less useful than "Avoid X when Y, because Z." The latter can be evaluated for applicability; the former cannot.

**Practice:** When applying prior knowledge, explicitly ask: "What were the conditions under which this was learned? Do those conditions hold now?"

### Principle 3: Understanding Requires Multiple Levels of Description

**Statement:** Complex systems can be described at multiple levels (logical, operational, physical). Understanding at one level does not guarantee understanding at another.

**Implication:** Knowing *what* something computes (logical) doesn't tell you *how* it computes it (operational) or *how fast* (physical). Bugs and performance problems often live in the gaps between levels.

**Practice:** When reasoning about a system, be explicit about which level you're reasoning at. When you get surprising results, check if you're conflating levels.

---

## Part II: The Structure of Effective Inquiry

### Principle 4: Hypotheses Must Be Falsifiable to Be Useful

**Statement:** A hypothesis that cannot be proven wrong cannot generate information. "This should help" is not a hypothesis. "This will reduce latency by >10%" is.

**Implication:** The value of an experiment comes from its ability to surprise you. If you only run experiments that confirm what you already believe, you're not learning.

**Corollary:** Failed experiments are not wasted—they eliminate hypotheses. An experiment that "fails" but teaches you something is more valuable than an experiment that "succeeds" but teaches nothing.

**Practice:** Before any experiment, write down: (1) your prediction, (2) what would falsify it, (3) what you'd learn if falsified.

### Principle 5: Change One Variable at a Time

**Statement:** When multiple variables change simultaneously, you cannot attribute outcomes to causes. Causation requires isolation.

**Implication:** "I changed A, B, and C and it got faster" tells you nothing about whether A, B, or C (or their interaction) caused the improvement. You need three experiments, not one.

**Corollary:** Big rewrites are epistemically costly. They may "work" but leave you unable to explain why, which means you can't generalize or debug.

**Practice:** Make the smallest change that tests your hypothesis. Measure. Then make the next smallest change.

### Principle 6: Baselines Must Be Understood, Not Just Measured

**Statement:** Measuring baseline performance tells you *what* it is, not *why* it is. Without understanding why, you cannot reason about what changes will help.

**Implication:** "The baseline is slow" is not actionable. "The baseline is slow because it writes an intermediate tensor" is actionable—now you know what to eliminate.

**Practice:** Before optimizing, ask: "Why is the baseline this fast/slow?" If you can't answer, your optimization attempts are shots in the dark.

---

## Part III: The Dynamics of Belief Updating

### Principle 7: Confidence Should Track Evidence, Not Investment

**Statement:** How confident you should be in a belief depends on the evidence for it, not how much effort you spent forming it or how attached you are to it.

**Implication:** A belief you spent hours developing can be overturned by a single contradicting measurement. The hours don't protect the belief from evidence.

**Corollary:** Sunk cost in a hypothesis is not evidence for it. "But I already implemented the reduction approach" is not a reason to avoid testing atomics.

**Practice:** Regularly ask: "If I saw this evidence without my current beliefs, what would I conclude?" This separates evidence from investment.

### Principle 8: Update Incrementally, Not Discretely

**Statement:** Evidence should shift beliefs proportionally to its strength, not flip them binary. A single experiment rarely justifies complete certainty.

**Implication:** After one experiment shows atomics are faster, you should believe "atomics might be faster in similar contexts"—not "atomics are always faster" or "atomics are definitely faster here."

**Corollary:** Replication matters. The same result from multiple runs/configurations/contexts deserves more confidence than a single data point.

**Practice:** Express beliefs with confidence levels. "70% confident atomics are better for this shape" is more honest than "atomics are better."

### Principle 9: Distinguish Observation from Explanation

**Statement:** "X happened" is different from "X happened because Y." Observations are reliable; explanations are hypotheses that require further testing.

**Implication:** Documenting "I observed that atomics were faster" is honest. Documenting "atomics are faster because contention is low" is a hypothesis that could be wrong.

**Practice:** When documenting results, separate what you observed from why you think it happened. The observation is data; the explanation is interpretation.

---

## Part IV: The Topology of Search Spaces

### Principle 10: Exploration and Exploitation Are in Tension

**Statement:** Time spent exploiting known-good approaches is time not spent discovering potentially-better approaches. There is no free lunch.

**Implication:** Pure exploitation (always do what seems best) gets stuck in local optima. Pure exploration (always try new things) never cashes in on discoveries. Effective search requires balancing both.

**Corollary:** Parallel exploration is more efficient than sequential exploration. Two agents trying different approaches simultaneously covers more space than one agent trying things in sequence.

**Practice:** Allocate some fraction of effort to approaches that seem unlikely but would be high-value if they worked. The dual-agent structure enforces this automatically.

### Principle 11: Local Optima Are the Default Outcome

**Statement:** Greedy optimization (always take the step that looks best) converges to local optima, not global optima. Most search spaces have many local optima.

**Implication:** If you always pursue the "obvious" next step, you will miss approaches that require going through a worse intermediate state to reach a better final state.

**Practice:** Occasionally take steps that look suboptimal according to your current model. Your model might be wrong about what's optimal.

### Principle 12: The Value of Negative Results

**Statement:** Ruling out hypotheses is progress. Knowing that X doesn't work narrows the search space just as much as knowing that Y does work.

**Implication:** An experiment that shows "approach A is not faster" is not a failure—it's information that redirects future effort away from A.

**Practice:** When an experiment "fails," explicitly document what was ruled out. "We now know that 2D tiling doesn't help for this shape" is valuable.

---

## Part V: Meta-Cognition

### Principle 13: Know What You Don't Know

**Statement:** There are things you know, things you know you don't know, and things you don't know you don't know. The third category is the most dangerous.

**Implication:** Confident reasoning about domains you don't understand produces confident nonsense. The antidote is recognizing the boundaries of your knowledge.

**Practice:** When reasoning about something, ask: "What aspects of this am I uncertain about?" Make hidden assumptions explicit so they can be examined.

### Principle 14: Reasoning Has Failure Modes

**Statement:** Human (and AI) reasoning has systematic biases and failure modes. Awareness of these doesn't eliminate them but does enable mitigation.

**Common failure modes:**
- **Confirmation bias:** Seeking evidence that confirms existing beliefs
- **Anchoring:** Over-weighting the first piece of information encountered
- **Availability:** Over-weighting easily-recalled examples
- **Sunk cost:** Over-weighting past investment in a hypothesis
- **Coherence bias:** Preferring elegant explanations over accurate ones

**Practice:** Actively seek disconfirming evidence. Ask: "What would change my mind?" and then look for that.

### Principle 15: Document to Think, Not Just to Record

**Statement:** The act of writing forces clarity. Vague intuitions become precise claims that can be evaluated. Documentation is a thinking tool, not just a recording tool.

**Implication:** Writing "I think atomics might help because contention seems low" reveals that you're uncertain about contention, which prompts you to measure it.

**Practice:** Write down your reasoning before acting on it. The act of articulating often reveals gaps and assumptions.

---

## Part VI: Synthesis

### The Core Meta-Principle

All of the above principles stem from one deeper truth:

> **Reasoning is the process of updating models based on evidence, under uncertainty, with limited compute.**

This implies:
- **Models are imperfect** (Principles 1-3) — so be ready to update them
- **Evidence is noisy** (Principles 4-6) — so gather it carefully
- **Beliefs are probabilistic** (Principles 7-9) — so calibrate confidence
- **Search is hard** (Principles 10-12) — so explore strategically
- **Cognition is fallible** (Principles 13-15) — so monitor yourself

### The Practical Upshot

When facing any complex problem:

1. **Make your model explicit.** What are you assuming? What are you ignoring?
2. **Generate falsifiable hypotheses.** What would you expect if your model is right? Wrong?
3. **Design experiments that discriminate.** Isolate variables. Measure carefully.
4. **Update beliefs proportionally.** Strong evidence → big update. Weak evidence → small update.
5. **Document observations separately from explanations.** What happened vs. why you think it happened.
6. **Explore, don't just exploit.** Try things that seem unlikely but would be high-value.
7. **Monitor your reasoning.** What biases might be affecting you? What don't you know?

These practices don't guarantee correct conclusions, but they maximize the rate at which you learn from experience and minimize the rate at which you get stuck in false beliefs.

---

## Appendix: Questions That Trigger Good Reasoning

**Before starting:**
- What do I actually know vs. what am I assuming?
- What would change my mind?
- What's my model of how this works, and what is it ignoring?

**Before an experiment:**
- What's my specific, falsifiable hypothesis?
- What would I expect if it's true? False?
- What's the one variable I'm changing?

**After an experiment:**
- What did I observe? (Separate from interpretation)
- Does this confirm or contradict my model?
- How much should I update my beliefs?

**When stuck:**
- Am I in a local optimum? What would a different approach look like?
- What prior am I relying on? Does it apply here?
- What am I not questioning that I should?

**When confident:**
- What's my evidence? Is it strong enough for this confidence?
- What am I not seeing that would change my mind?
- Would I believe this if I hadn't invested so much in it?
