"""
ndi.fun.plot - Plotting utility functions.

MATLAB equivalents: +ndi/+fun/+plot/bar3.m, multichan.m, stimulusTimeseries.m

Provides plotting utilities for NDI data visualization using matplotlib.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def bar3(
    data_table: Any,
    grouping_variables: list[str],
    plotting_variable: str,
) -> Any:
    """Create a 3-way grouped bar chart from table data.

    MATLAB equivalent: ndi.fun.plot.bar3

    Takes a pandas DataFrame and visualizes the mean of *plotting_variable*
    across three categorical factors specified in *grouping_variables*.

    Args:
        data_table: A pandas DataFrame containing the data.
        grouping_variables: List of exactly 3 column names to group by.
            Variable 1 -> subplots, Variable 2 -> x-axis clusters,
            Variable 3 -> individual bars (color-coded).
        plotting_variable: Column name of the numeric variable to plot
            (the mean is shown).

    Returns:
        The matplotlib Figure object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If *grouping_variables* does not have exactly 3 elements.

    Example::

        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     'Region': ['A','A','B','B'] * 3,
        ...     'Quarter': ['Q1','Q2'] * 6,
        ...     'Product': ['X','X','X','X','Y','Y','Y','Y','Z','Z','Z','Z'],
        ...     'Sales': range(12),
        ... })
        >>> fig = bar3(df, ['Region', 'Quarter', 'Product'], 'Sales')
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for ndi.fun.plot. " "Install it with: pip install matplotlib"
        ) from exc

    import pandas as pd

    if len(grouping_variables) != 3:
        raise ValueError("grouping_variables must have exactly 3 elements")

    df = data_table if isinstance(data_table, pd.DataFrame) else pd.DataFrame(data_table)

    # Extract unique groups for each variable
    groups = []
    group_indices = []
    for var in grouping_variables:
        cats = df[var].unique()
        # MATLAB's unique on a table column sorts in the column's OWN order,
        # so numeric categories sort numerically. Sorting every category by
        # str() put 10 before 2. Fall back to str only for genuinely mixed
        # types, which have no natural order.
        try:
            cats_sorted = sorted(cats)
        except TypeError:
            cats_sorted = sorted(cats, key=str)
        cat_map = {c: i for i, c in enumerate(cats_sorted)}
        groups.append(cats_sorted)
        group_indices.append(df[var].map(cat_map).values)

    g1_size = len(groups[0])
    g2_size = len(groups[1])
    g3_size = len(groups[2])

    # Color map for inner group.
    #
    # plt.cm.get_cmap was REMOVED in matplotlib 3.9, so this raised
    # AttributeError on any current install and the function could not run
    # at all. plt.get_cmap is the supported spelling and has been since 3.5.
    #
    # MATLAB uses lines(N), which cycles a seven-colour palette; tab10
    # cycles ten. Both are "a distinct colour per inner group", which is
    # what the MATLAB comment asks for, and neither name is part of the
    # contract.
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(g3_size)]

    fig, axes = plt.subplots(1, g1_size, figsize=(5 * g1_size, 4), squeeze=False)
    axes = axes.flatten()

    for i in range(g1_size):
        ax = axes[i]
        for j in range(g2_size):
            for k in range(g3_size):
                mask = (group_indices[0] == i) & (group_indices[1] == j) & (group_indices[2] == k)
                vals = df.loc[mask, plotting_variable].values
                x = j * (g3_size + 1) + k + 1
                if len(vals) > 0:
                    # MATLAB's mean() PROPAGATES NaN, so a group holding one
                    # missing value shows no bar there rather than the mean
                    # of the rest. np.nanmean quietly reported the rest.
                    ax.bar(x, np.mean(vals), color=colors[k])

        # Format subplot
        tick_positions = [(g3_size + 1) * j + (g3_size + 1) / 2 for j in range(g2_size)]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(g) for g in groups[1]])
        ax.set_title(str(groups[0][i]))
        ax.set_ylabel(plotting_variable)

        if i == g1_size - 1:
            # Add legend on last subplot
            from matplotlib.patches import Patch

            handles = [Patch(facecolor=colors[k], label=str(groups[2][k])) for k in range(g3_size)]
            ax.legend(handles=handles, frameon=False)

    fig.tight_layout()
    return fig


def multichan(
    data: np.ndarray,
    t: np.ndarray,
    space: float,
) -> list[Any]:
    """Plot multiple channels of data with vertical spacing.

    MATLAB equivalent: ndi.fun.plot.multichan

    Plots multiple channels of *data* (assumed to be
    ``num_samples x num_channels``) on the current axes, offsetting each
    channel vertically by *space*.

    Args:
        data: 2-D array of shape ``(num_samples, num_channels)``.
        t: 1-D time array of length ``num_samples``.
        space: Vertical spacing between channels.

    Returns:
        List of matplotlib Line2D objects, one per channel.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for ndi.fun.plot. " "Install it with: pip install matplotlib"
        ) from exc

    data = np.asarray(data)
    t = np.asarray(t)

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    num_channels = data.shape[1]
    handles = []

    ax = plt.gca()
    for i in range(num_channels):
        (h,) = ax.plot(t, i * space + data[:, i], color=(0.7, 0.7, 0.7))
        handles.append(h)

    return handles


def stimulusTimeseries(
    stimulus_probe: Any,
    timeref: Any,
    y: float,
    *,
    stimid: list | np.ndarray | None = None,
    linewidth: float = 2.0,
    linecolor: tuple[float, float, float] = (0.0, 0.0, 0.0),
    FontSize: float = 12.0,
    FontWeight: str = "normal",
    FontColor: tuple[float, float, float] = (0.0, 0.0, 0.0),
    textycoord: float | None = None,
    HorizontalAlignment: str = "center",
) -> tuple[list[Any], list[Any], Any, Any]:
    """Plot stimulus occurrence as thick bars on a time series plot.

    MATLAB equivalent: ndi.fun.plot.stimulusTimeseries

    Reads stimulus timing data from a probe and plots each stimulus
    presentation as a horizontal bar at the given y-coordinate.

    Args:
        stimulus_probe: An NDI probe/element object with a
            ``readtimeseries`` method.
        timeref: An :class:`ndi.time.ndi_time_timereference` specifying the time
            reference for the plot.
        y: Y-coordinate at which to draw the stimulus bars.
        stimid: Optional stimulus ID numbers.  If *None*, the function
            attempts to read ``stimid`` from the probe data.
        linewidth: Width of the stimulus bars.
        linecolor: RGB tuple for bar color.
        FontSize: Font size for stimulus ID labels.
        FontWeight: Font weight for labels (``'normal'`` or ``'bold'``).
        FontColor: RGB tuple for label color.
        textycoord: Y-coordinate for text labels.  Defaults to ``y + 1``.
        HorizontalAlignment: Horizontal alignment for labels.

    Returns:
        Tuple ``(h_lines, h_texts, stimulus_data, stimulus_time_data)``
        where *h_lines* are the line handles, *h_texts* are text handles,
        *stimulus_data* and *stimulus_time_data* are the raw data read
        from the probe.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If stimulus time data lacks ``stimon``/``stimoff``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for ndi.fun.plot. " "Install it with: pip install matplotlib"
        ) from exc

    # Read stimulus data from the probe
    stimulus_data, stimulus_time_data, _ = stimulus_probe.readtimeseries(
        timeref, float("-inf"), float("inf")
    )

    # Resolve stimid
    if stimid is None:
        if isinstance(stimulus_data, dict) and "stimid" in stimulus_data:
            stimid = stimulus_data["stimid"]
        elif isinstance(stimulus_data, list):
            ids = []
            for entry in stimulus_data:
                if isinstance(entry, dict) and "stimid" in entry:
                    ids.extend(
                        entry["stimid"] if isinstance(entry["stimid"], list) else [entry["stimid"]]
                    )
            stimid = ids if ids else None

    # Extract stimon / stimoff
    if isinstance(stimulus_time_data, dict):
        stimon = stimulus_time_data.get("stimon")
        stimoff = stimulus_time_data.get("stimoff")
    elif hasattr(stimulus_time_data, "stimon") and hasattr(stimulus_time_data, "stimoff"):
        stimon = stimulus_time_data.stimon
        stimoff = stimulus_time_data.stimoff
    else:
        raise ValueError("stimulus_time_data must contain 'stimon' and 'stimoff' fields")

    if stimon is None or stimoff is None:
        raise ValueError("stimulus_time_data must contain 'stimon' and 'stimoff' fields")

    stimon = np.asarray(stimon).ravel()
    stimoff = np.asarray(stimoff).ravel()

    if textycoord is None:
        textycoord = y + 1

    ax = plt.gca()
    h_lines = []
    h_texts = []

    for idx in range(len(stimon)):
        (h,) = ax.plot(
            [stimon[idx], stimoff[idx]],
            [y, y],
            linewidth=linewidth,
            color=linecolor,
            solid_capstyle="butt",
        )
        h_lines.append(h)

        if stimid is not None and idx < len(stimid):
            mid = (stimon[idx] + stimoff[idx]) / 2
            ht = ax.text(
                mid,
                textycoord,
                str(stimid[idx]),
                fontsize=FontSize,
                fontweight=FontWeight,
                color=FontColor,
                ha=HorizontalAlignment,
                va="bottom",
            )
            h_texts.append(ht)

    return h_lines, h_texts, stimulus_data, stimulus_time_data


def plot_extracellular_spikeshapes(
    S: Any,
    space: float,
    g: list[Any] | None = None,
) -> list[Any]:
    """Plot the spike shapes of extracellularly recorded neurons in a session.

    MATLAB equivalent: ``ndi.fun.plot_extracellular_spikeshapes`` -- note that
    MATLAB places this at the top of ``+fun``, not inside ``+fun/+plot``, so
    it is re-exported from :mod:`ndi.fun` and the mirror path
    ``ndi.fun.plot_extracellular_spikeshapes`` is the one to call.

    Searches *S* for extracellular documents and plots each one's mean
    waveform on its own panel of a 4x4 super-subplot grid, then puts every
    panel on common axes.

    Args:
        S: The session to search.
        space: Spacing between multichannel waveforms, in the same units as
            the spike waveform.
        g: Pre-fetched documents. When omitted, they are searched for.

    Returns:
        The list of documents plotted.

    Raises:
        ImportError: If matplotlib is not installed.

    Note:
        Two deliberate departures from the MATLAB source, both reported for
        an upstream fix:

        - MATLAB computes the shared x-limit as
          ``x_axis(2) = max(x_axis(1), max(...))``, reading index 1 -- the
          running *minimum* -- where it means index 2. The upper limit
          therefore tracks the minimum rather than accumulating the maximum.
          This port accumulates correctly.
        - MATLAB's help text says it searches for ``neuron_extracellular``
          documents, but the code queries ``extracellular``. The code is
          followed here, since that is the observable behaviour.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for ndi.fun.plot. " "Install it with: pip install matplotlib"
        ) from exc

    from vlt.plot import supersubplot

    from ndi.query import ndi_query

    if g is None:
        g = S.database_search(ndi_query("").isa("extracellular"))

    fig = plt.figure()

    x_axis = [float("inf"), float("-inf")]
    y_axis = [float("inf"), float("-inf")]

    for i, doc in enumerate(g):
        supersubplot(fig, 4, 4, i + 1)
        plt.cla()
        props = doc.document_properties if hasattr(doc, "document_properties") else doc
        gi = props["neuron_extracellular"]
        times = np.asarray(gi["waveform_sample_times"])
        multichan(np.asarray(gi["mean_waveform"]), times, space)
        x_axis[0] = min(x_axis[0], float(np.min(times)))
        # MATLAB reads x_axis(1) here; see the Note above.
        x_axis[1] = max(x_axis[1], float(np.max(times)))
        bottom, top = plt.gca().get_ylim()
        y_axis = [min(bottom, y_axis[0]), max(top, y_axis[1])]

    for i in range(len(g)):
        supersubplot(fig, 4, 4, i + 1)
        plt.axis([x_axis[0], x_axis[1], y_axis[0], y_axis[1]])

    return g


def fieldImage(
    ax: Any,
    im: np.ndarray,
    *,
    ImageRange: tuple[float, float] = (1, 99.5),  # noqa: N803 - MATLAB's option name
    Offset: tuple[float, float] = (0, 0),  # noqa: N803 - MATLAB's option name
) -> Any:
    """Show a reference image of an imaging field in gray, in true color.

    MATLAB equivalent: ndi.fun.plot.fieldImage

    Shows the matrix ``im`` in the matplotlib axes ``ax`` as a gray image,
    with the pixel grid as the coordinates (x is the column, y is the row, y
    increases downward), so that symbols can be drawn on top. The image is
    drawn in true color, so the color map of the axes stays free for a color
    bar.

    Args:
        ax: A matplotlib Axes.
        im: ``(rows, columns)`` array.
        ImageRange: The percentiles of ``im`` shown as black and white.
        Offset: Draw the image shifted: the pixel at column c and row r is
            drawn at ``x = c - Offset[0]`` and ``y = r - Offset[1]``.

    Returns:
        The matplotlib AxesImage.

    Python-specific Notes:
        Pixel coordinates are MATLAB's: the centre of the first pixel is at
        (1, 1), not (0, 0). The positions NDI stores for cells (the
        'imageROI' documents) are in those coordinates, so they land on the
        right pixels without a shift.
    """
    im = np.asarray(im, dtype=float)
    if im.ndim != 2:
        raise ValueError("im must be a 2-D array.")
    v = np.sort(im[~np.isnan(im)])

    def at_percentile(p: float) -> float:
        # MATLAB: v(max(1, round(p/100 * numel(v)))), round half away from zero
        k = max(1, int(np.floor(p / 100 * v.size + 0.5)))
        return float(v[min(k, v.size) - 1])

    lo, hi = at_percentile(ImageRange[0]), at_percentile(ImageRange[1])
    if hi <= lo:
        hi = lo + 1
    scaled = np.clip((im - lo) / (hi - lo), 0, 1)
    rows, cols = im.shape
    h = ax.imshow(
        np.repeat(scaled[:, :, None], 3, axis=2),
        extent=(
            0.5 - Offset[0],
            cols + 0.5 - Offset[0],
            rows + 0.5 - Offset[1],
            0.5 - Offset[1],
        ),
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    return h


def roiOutlines(
    ax: Any,
    verticesX: Any,  # noqa: N803 - MATLAB's argument name
    verticesY: Any,  # noqa: N803 - MATLAB's argument name
    *,
    Color: tuple[float, float, float] = (0, 0.6, 1),  # noqa: N803 - MATLAB's option name
    LineWidth: float = 0.5,  # noqa: N803 - MATLAB's option name
) -> list[Any]:
    """Draw the outlines of cells on an image.

    MATLAB equivalent: ndi.fun.plot.roiOutlines

    Draws, in the matplotlib axes ``ax``, the closed outline of each cell.
    ``verticesX`` and ``verticesY`` are sequences with the coordinates of the
    outline of each cell (empty entries are skipped).

    Args:
        ax: A matplotlib Axes.
        verticesX: One array of x coordinates per cell.
        verticesY: One array of y coordinates per cell.
        Color: The color of the outlines.
        LineWidth: The width of the lines.

    Returns:
        The list of matplotlib Line2D objects drawn.
    """
    if LineWidth <= 0:
        raise ValueError("LineWidth must be positive.")
    h: list[Any] = []
    for vx, vy in zip(list(verticesX), list(verticesY)):
        vx = np.asarray(vx, dtype=float).reshape(-1)
        vy = np.asarray(vy, dtype=float).reshape(-1)
        if vx.size == 0:
            continue
        (line,) = ax.plot(
            np.append(vx, vx[0]), np.append(vy, vy[0]), "-", color=Color, linewidth=LineWidth
        )
        h.append(line)
    return h
