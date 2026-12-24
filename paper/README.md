# Inventories of the article

Tables left out of the PDF of *The Decay Record: Auditing Released Language Models from Embedding Rows That Receive No Gradient*. The article's result files produce them, and the appendices cite them by name.

| File | Contents | Appendix |
|---|---|---|
| `screening.csv` | every screened repository, with its groups of rows, their sizes, verdicts and spreads relative to the χ spread | C |
| `families.csv` | record of the padding rows of models released without training code, with the σ factor for each reading | C |
| `recent-models.csv` | record of the readable models released in 2024 and 2025 | C, D |
| `llama.csv` | Llama 1 and 2: invalid-byte rows against the recipes of the papers | D |
| `audit-detail.csv` | the audit model by model, with the source of each schedule | D |
| `padding-without-step0.csv` | Pythia and OLMo 7B read from the initialization instead of `step0` | B |
| `pythia-files-final.csv` | Pythia files whose padding rows hold the final model | B |
| `pythia-checkpoints-without-matching-file.txt` | Pythia checkpoints with no published file that matches them | B |
| `survey-phases.csv` | every phase of the runs read in the survey of 16-bit updates | E |
| `survey-high-pairs.csv` | pairs with a high fraction of identical coordinates in phases that are not 16-bit | E |
| `survey-sensitivity.csv` | verdicts under the variants of the survey's rule | E |
| `survey-corrections.csv` | corrections made before or during the survey | E |
