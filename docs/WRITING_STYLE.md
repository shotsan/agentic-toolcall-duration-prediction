# Writing style guide for this paper

Rules distilled from the sources below, adapted to this paper. The sources were read on Dec 11, 2026; the text here paraphrases them.

- Simon Peyton Jones, [How to write a great research paper](https://simon.peytonjones.org/great-research-paper/)
- Jennifer Widom, [Tips for writing technical papers](https://cs.stanford.edu/people/widom/paper-writing.html)
- Michael Ernst, [How to write a technical paper](https://homes.cs.washington.edu/~mernst/advice/write-technical-paper.html)
- Roy Levin and David Redell, [How (and how not) to write a good systems paper](https://www.usenix.org/conferences/author-resources/how-and-how-not-write-good-systems-paper)
- Kayvon Fatahalian, [What makes a (graphics) systems paper beautiful](https://graphics.stanford.edu/~kayvonf/notes/systemspaper/)

## 1. One idea, stated early

- The paper has one idea (Peyton Jones's "one ping"). Ours: **estimate a tool call's duration from the work the command does, not from its first word.**
- Give the result away in the abstract and introduction (Ernst). The reader should meet no surprises later, only deeper explanation.
- Every section, paragraph, and sentence must support that idea. Cut anything that does not, even if true (Ernst). Do not narrate what we tried in the order we tried it.

## 2. Structure

**Abstract.** Problem, why it matters, why it is hard, what prior work does, our idea, what we measured, the main numbers (Widom; Peyton Jones's four sentences, extended).

**Introduction.** Widom's five questions, one paragraph each: What is the problem? Why does it matter? Why is it hard? Why do current approaches not suffice? What do we do and find? Then a bulleted list of contributions.

**Contributions are refutable** (Peyton Jones). Each one names a concrete artifact or measured fact and points to its section. Not "we study X"; instead "we measure X on N commands and find Y (§5)".

**No "the rest of this paper is organized as follows."** Use forward references inside the narrative instead (Peyton Jones).

**Related work** compares, not lists (Ernst, Levin and Redell). For each group of papers: what they do, how ours differs, in specific terms.

**State assumptions and limits plainly** (Levin and Redell, "Reality" and "Context"). Say at the outset what is implemented, what is measured, and what is not yet done. A reviewer must not discover a limitation on their own.

## 3. Running example

Use one example throughout (Ernst, Widom). Ours: two commands that both start with `ls`.
- `ls -la` takes 0.10 s.
- `ls -la && <repository tree walk>` takes 6.3 s.
- Continuum's first-word estimate is 0.13 s for both.

Introduce it in the first page, show it in a table, and return to it in the results.

## 4. Naming

- Give each predictor a descriptive name and use it everywhere: *bytecode count*, *weighted bytecode*, *complexity class*, *Cachegrind time*, *mispredict count*, *WCET bound*, *first-word mean*. Never "approach 1" or "our approach" (Ernst). With six predictors, "our method" is ambiguous.
- One term per concept, no elegant variation (Ernst). Fixed terms:
  - *tool call* (not "tool invocation", "action").
  - *command* for the bash string.
  - *duration* for measured wall-clock time; *estimate* for any predictor's output.
  - *work* for what the command computes; *rate* for the machine's time per unit of work.
  - *pin* for keeping the KV cache in GPU memory.

## 5. Sentences

- Active voice; the actor is visible (Ernst). "We replayed each command", not "each command was replayed".
- Past tense for what we did ("we measured"), present tense for what the paper shows and for facts ("Cachegrind time ranks long commands").
- "We" means the authors only. Do not write "we compute" for what software computes; do not write "in this section we discuss" (Ernst).
- No puffery or intensifiers: no "novel", "significant", "clearly", "obviously", "dramatically" (Ernst). Give the number and let the reader judge.
- Use "because", not "since" or "as", for causes (Ernst). Serial comma.
- Each paragraph opens with its point, then supports it (Ernst, "state the point first").
- Polite and factual about others' work: describe what a system does and where the estimate and the measurement differ. Never label prior work as wrong.
- Avoid in this paper: "honest", "real work", "fail", "error", "bug".

## 6. Numbers

- Do not report more digits than the measurement supports (Ernst). Durations: two significant digits or two decimals (0.10 s, 6.3 s). Rank correlations: two decimals (0.74).
- Use a consistent number of digits within a table.
- Exact counts can be exact (6,348 commands).
- State the denominator of every percentage and fraction.
- Never invent a metric. Report measured duration, each estimate, and Spearman rank correlation, which is a standard statistic that the scheduler's ordering question needs.

## 7. Figures and tables

- Every figure stands alone. The caption states what to conclude, not just what is shown (Ernst). Not "Scatter plot"; instead "Cachegrind time follows measured duration on long commands; the first-word mean stays flat."
- Text adds insight and does not repeat the table's numbers (Ernst); quote at most the one or two numbers that carry the argument.
- Vector graphics; figures at the top of a column.

## 8. Checklist before submission

1. Can the idea be stated in one sentence? Is it in the abstract and the first page?
2. Is every contribution refutable and forward-referenced?
3. Does the running example appear in the introduction and the results?
4. Is every predictor called by its name, consistently?
5. Are the assumptions and the main limitation stated before the results?
6. Does every caption state its conclusion?
7. Are all numbers traceable to `results/all_methods_table.csv` or `data/`?
8. Is the paper anonymous (no names, no repository URL)? Is the AI-use disclosure present?
9. Are all references complete and consistent (Widom)?
