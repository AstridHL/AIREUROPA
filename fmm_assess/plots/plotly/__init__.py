"""Interactive plotly versions of the matplotlib figures in the parent ``plots/``.

Each module mirrors its matplotlib sibling one directory up
(``fmm_assess.plots.<name>``) and returns a ``plotly.graph_objects.Figure``.
``pipeline._save_fig_plotly`` writes the figure to
``<out_dir>/pltly/<name>.html`` (always) and ``.<fmt>``
(if ``kaleido`` is importable).
"""
