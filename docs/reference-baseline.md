# Published Multi-GNN reference

Source: Béni Egressy, Luc von Niederhäusern, Jovan Blanuša, Erik Altman, Roger Wattenhofer, and Kubilay Atasu, "Provably Powerful Graph Neural Networks for Directed Multigraphs", AAAI 2024. arXiv:2306.11586. Code: https://github.com/IBM/Multi-GNN.

The paper's AML task is edge classification on IBM AMLworld. The split they describe is a 60/20/20 temporal split by timestamp. Minority-class F1 is the mean of five runs.

Prose result for AML Small HI:

- GIN alone: 28.7% minority-class F1. The results table cell reads 28.70 ± 1.13.
- GIN plus reverse message passing, port numbering, and ego IDs: 57.2%.
- Reverse message passing and port numbering account for almost all of that jump, to 56.9%. Ego IDs add little on this dataset when the other two are present.
- The same adaptations help PNA. Multi-PNA with edge updates is reported above the LightGBM and XGBoost baselines that use hand-built graph features.

The PRD asks for a reproduction within about 3 F1 points of that Multi-GNN-style baseline before any claimed improvement. That comparison has to use their timestamp split. MuleSight's default split also pins each laundering pattern to the split of its first transaction, which their paper does not do. Week 3 should read Table 2 from the PDF again before the reproduction target is locked. The HTML conversion of the table lost its column headers, so this note cites the prose figures rather than a reconstructed table.
