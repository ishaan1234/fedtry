# Paper draft

`main.tex` is the manuscript for *Medical Image Analysis* (Elsevier `elsarticle`, author-year references);
`references.bib` holds the references and `main.pdf` is the built draft. Figures come from
`results/final/figures/` (`scripts/fig_splits.py`, `scripts/figures.py`); every number comes from a file in
`results/final/` (see `docs/results.md`).

Build:

```bash
cd paper && latexmk -pdf main.tex
```

## Style rules used

The draft follows four well-known guides. Keep to them when editing.

- **Mensh and Kording (2017), "Ten simple rules for structuring papers", PLOS Comput Biol 13:e1005619.**
  One central message, carried by the title. Context, content, conclusion at every scale: the paper, each section,
  each paragraph (first sentence sets the topic, last sentence says what to remember). The abstract tells the whole
  story. Results sections have declarative headings that state the finding. The discussion says how the gap was
  filled, what the limits are and what follows.
- **Gopen and Swan (1990), "The Science of Scientific Writing", American Scientist 78:550-558.**
  Put old information at the start of a sentence and the new, important information at the end. Keep the subject
  close to its verb. Make the subject the thing the sentence is about.
- **Simon Peyton Jones, "How to write a great research paper" (Microsoft Research).**
  State the contributions explicitly and make them refutable, with a forward reference to the evidence for each.
  No "the rest of this paper is organized as follows". Be generous to other work and honest about weaknesses.
- **Orwell (1946), "Politics and the English Language".** Short words over long ones; cut words that do no work;
  active voice; plain English over jargon.

And, from Wikipedia's "Signs of AI writing" (WikiProject AI Cleanup), avoid the patterns that make text read as
machine-written: words such as *crucial, pivotal, delve, underscore, highlight* (as a verb), *robust, landscape,
leverage, foster, showcase, valuable, additionally*; "serves as" or "stands as" in place of "is"; "not only ... but
also" and "X rather than Y" constructions; lists of three for effect; inflated statements of significance; em dashes;
boldface for emphasis; and a closing paragraph about challenges and future outlook.

Other house rules: one word for one thing (*hospital*, never also *client* or *site*; *split* for the set of local
blocks; *sequences* for MRI inputs); Dice on a 0-1 scale with three decimals; every number traceable to
`results/final/`.

## Before submission

- Check the author name, affiliation and e-mail on the title page.
- Read the journal's current guide for authors (abstract length, highlights, graphical abstract).
- Re-check every reference against the publisher's page; the BibTeX entries were assembled by hand.
