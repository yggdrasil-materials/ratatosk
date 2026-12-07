# Notebooks

The repository includes [Marimo] notebooks[^1] that show how to use the package interactively.

## Installation

To be able to use the notebooks you need to have [Marimo] and its dependencies installed in your virtual
environment.

```shell
pip install ratatosk --group notebooks
```

The [Marimo documentation][marimo_docs] are comprehensive, to load and edit the notebook you can, from the base of the
cloned repository run...

```shell
marimo edit notebooks
```

The notebook is fully commented and explains each step that is being taken with the aim of showing you how to load files
and setup the configuration to undertake your own custom analyses.

[^1]: Marimo notebooks are used as they offer some [advantages][marimo_advantages] over Jupyter Notebooks, the most
useful being a "_reactive execution model_" which means that when running a cell any previous cells that it depends on
are automatically re-run.

[Marimo]: https://marimo.io
[marimo_advantages]: https://marimo.io/features/vs-jupyter-alternative#how-marimo-fixes-notebooks
[marimo_docs]: https://docs.marimo.io/guides/
