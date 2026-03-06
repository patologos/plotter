"""
General Data Plotter - CSV/TSV/TXT file viewer with automatic column detection.

Reads almost any delimited data file, guesses X/Y column roles from headers,
and offers appropriate plot modes (Magnitude, Phase, Mag+Phase dual-axis, All).

----------------------------------------------------------------------------
"THE BEER-WARE LICENSE" (Revision 42):
The author(s) of this file wrote it. As long as you retain this notice you
can do whatever you want with this stuff. If we meet some day, and you think
this stuff is worth it, you can buy me a beer in return.
----------------------------------------------------------------------------
"""

import sys
import os
import csv
import io
import re
import numpy as np

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QListWidget, QListWidgetItem, QPushButton, QGroupBox,
        QCheckBox, QComboBox, QLabel, QTabBar, QFileDialog, QStatusBar,
        QMessageBox, QSizePolicy, QScrollArea, QFrame, QToolBar, QAction,
    )
    from PyQt5.QtCore import Qt, pyqtSignal as Signal, QSize
    from PyQt5.QtGui import QFont, QColor
    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg, NavigationToolbar2QT,
    )
except ImportError:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QListWidget, QListWidgetItem, QPushButton, QGroupBox,
        QCheckBox, QComboBox, QLabel, QTabBar, QFileDialog, QStatusBar,
        QMessageBox, QSizePolicy, QScrollArea, QFrame, QToolBar,
    )
    from PySide6.QtCore import Qt, Signal, QSize
    from PySide6.QtGui import QFont, QColor, QAction
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg, NavigationToolbar2QT,
    )

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


# ---------------------------------------------------------------------------
# Color Palette (Nature-journal style, matching snpviewer)
# ---------------------------------------------------------------------------

class NatureColors:
    RED      = '#E64B35'
    CYAN     = '#4DBBD5'
    GREEN    = '#00A087'
    BLUE     = '#3C5488'
    SALMON   = '#F39B7F'
    SLATE    = '#8491B4'
    MINT     = '#91D1C2'
    DARK_RED = '#DC0000'
    BROWN    = '#7E6148'
    TAN      = '#B09C85'

    CYCLE      = [RED, BLUE, GREEN, CYAN, SALMON, SLATE, MINT, DARK_RED, BROWN, TAN]
    LINESTYLES = ['-', '--', '-.', ':']

    BG_LIGHT       = '#FAFAFA'
    BORDER         = '#D0D0D0'
    TEXT           = '#333333'
    TEXT_SECONDARY = '#666666'

    @staticmethod
    def get_color(index):
        return NatureColors.CYCLE[index % len(NatureColors.CYCLE)]

    @staticmethod
    def get_linestyle(file_idx):
        return NatureColors.LINESTYLES[file_idx % len(NatureColors.LINESTYLES)]

    @staticmethod
    def apply_matplotlib_defaults():
        plt.rcParams.update({
            'font.family':       'sans-serif',
            'font.sans-serif':   ['Arial', 'Helvetica', 'DejaVu Sans'],
            'font.size':         10,
            'axes.labelsize':    11,
            'axes.titlesize':    12,
            'axes.titleweight':  'bold',
            'axes.linewidth':    0.8,
            'axes.edgecolor':    '#333333',
            'xtick.labelsize':   9,
            'ytick.labelsize':   9,
            'xtick.direction':   'in',
            'ytick.direction':   'in',
            'xtick.major.size':  4,
            'ytick.major.size':  4,
            'legend.fontsize':   9,
            'legend.framealpha': 0.9,
            'legend.edgecolor':  '#cccccc',
            'figure.facecolor':  'white',
            'axes.facecolor':    '#F5F5F5',
            'axes.grid':         False,
            'lines.linewidth':   1.8,
            'axes.prop_cycle':   plt.cycler('color', NatureColors.CYCLE),
        })


# ---------------------------------------------------------------------------
# Column role constants
# ---------------------------------------------------------------------------

class ColumnRole:
    X         = 'x'
    MAGNITUDE = 'magnitude'
    PHASE     = 'phase'
    SKIP      = 'skip'
    OTHER     = 'other'

    LABELS = {
        X:         'X axis',
        MAGNITUDE: 'Magnitude',
        PHASE:     'Phase',
        SKIP:      'Skip',
        OTHER:     'Other',
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_unit(header):
    """Extract unit string from brackets/parentheses: '|Z| [Ω]' → 'Ω'."""
    m = re.search(r'[\[\(]([^\]\)]+)[\]\)]', header)
    return m.group(1).strip() if m else ''


_FREQ_PREFIXES = [
    (1e12, 'THz'), (1e9, 'GHz'), (1e6, 'MHz'), (1e3, 'kHz'), (1, 'Hz'),
]


def auto_freq_scale(freq_hz):
    """Return (scaled_array, unit_string) with the best engineering prefix."""
    f_max = float(np.max(np.abs(freq_hz))) if len(freq_hz) else 0.0
    for divisor, unit in _FREQ_PREFIXES:
        if f_max >= divisor:
            return freq_hz / divisor, unit
    return freq_hz, 'Hz'


def is_freq_column(header):
    hl = header.lower()
    return any(kw in hl for kw in ['freq', ' hz', 'khz', 'mhz', 'ghz', 'thz',
                                    '[hz', '(hz', 'hertz'])


def suggest_log_x(x_data):
    """True when X spans more than ~2 decades — good for log scale."""
    pos = x_data[x_data > 0]
    return len(pos) >= 2 and (np.max(pos) / np.min(pos)) > 100


# ---------------------------------------------------------------------------
# Column classification
# ---------------------------------------------------------------------------

_X_KEYWORDS    = ['freq', 'hz', 'khz', 'mhz', 'ghz', 'thz',
                  'time', 'wavelength', 'position', 'distance', 'depth']
_PHASE_KEYWORDS = ['phase', 'angle', 'θ', 'theta', 'phi', 'psi',
                   'arg', 'deg', 'degree', '°', 'rad', 'radian']
_MAG_KEYWORDS   = ['|z|', '|s|', '|y|', '|h|', '|g|',
                   'impedance', 'admittance', 'magnitude', 'mag',
                   'amplitude', 'amp', 'abs', 'modulus',
                   'voltage', 'current', 'power', 'energy',
                   'force', 'pressure', 'stress', 'strain',
                   'db', 'decibel', 'level', 'intensity']
_SKIP_KEYWORDS  = ['status', 'flag', 'error', 'valid', 'pass',
                   'fail', 'ok', 'quality', 'remark', 'note', 'comment', 'index']


def classify_columns(headers, data):
    """
    Assign a ColumnRole to every column using keyword matching + data heuristics.
    Returns a list of role strings, one per column.
    """
    n = len(headers)
    roles = [None] * n
    x_assigned = False

    for i, h in enumerate(headers):
        hl = h.lower()

        if any(kw in hl for kw in _SKIP_KEYWORDS):
            roles[i] = ColumnRole.SKIP
            continue

        if any(kw in hl for kw in _X_KEYWORDS) and not x_assigned:
            roles[i] = ColumnRole.X
            x_assigned = True
            continue

        if any(kw in hl for kw in _PHASE_KEYWORDS):
            roles[i] = ColumnRole.PHASE
            continue

        if '|' in h or any(kw in hl for kw in _MAG_KEYWORDS):
            roles[i] = ColumnRole.MAGNITUDE
            continue

    # Data-level checks for unclassified columns
    for i in range(n):
        if roles[i] is not None:
            continue
        if data is None or data.ndim < 2 or data.shape[1] <= i:
            roles[i] = ColumnRole.OTHER
            continue

        col = data[:, i]
        valid = col[~np.isnan(col)]

        # Binary 0/1 column → skip
        if len(np.unique(valid)) <= 2 and set(np.unique(valid)).issubset({0.0, 1.0}):
            roles[i] = ColumnRole.SKIP
            continue

        # First monotonic column with no X yet → X candidate
        if not x_assigned and len(valid) > 1 and np.all(np.diff(valid) >= 0):
            roles[i] = ColumnRole.X
            x_assigned = True
            continue

        roles[i] = ColumnRole.OTHER

    # Fill any remaining None
    for i in range(n):
        if roles[i] is None:
            roles[i] = ColumnRole.OTHER

    # Guarantee at least one X column (use first non-skip column)
    if not x_assigned:
        for i in range(n):
            if roles[i] != ColumnRole.SKIP:
                roles[i] = ColumnRole.X
                break

    return roles


# ---------------------------------------------------------------------------
# DataFile: parsed data + column metadata
# ---------------------------------------------------------------------------

class DataFile:
    """A single loaded data file with auto-classified columns."""

    def __init__(self, filepath):
        self.filepath     = filepath
        self.basename     = os.path.basename(filepath)
        self.headers      = []      # list[str]
        self.data         = None    # float array (n_rows × n_cols)
        self.col_roles    = []      # list[ColumnRole.*]
        self.numeric_mask = []      # list[bool]
        self._load()

    # ------------------------------------------------------------------

    def _sniff_sep(self):
        with open(self.filepath, encoding='utf-8', errors='replace') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith(('#', '!')):
                    try:
                        d = csv.Sniffer().sniff(s, delimiters=',\t; |')
                        return d.delimiter
                    except csv.Error:
                        break
        return ','

    def _load(self):
        if _HAS_PANDAS:
            self._load_pandas()
        else:
            self._load_csv()
        if self.data is not None and self.headers:
            self.col_roles = classify_columns(self.headers, self.data)

    def _load_pandas(self):
        sep = self._sniff_sep()
        df = pd.read_csv(
            self.filepath, sep=sep, comment='#',
            skip_blank_lines=True, engine='python',
        )
        df.columns = [str(c).strip() for c in df.columns]
        self.headers = list(df.columns)
        numeric_cols = set(df.select_dtypes(include=[np.number]).columns)
        self.numeric_mask = [c in numeric_cols for c in self.headers]
        cols = []
        for col in self.headers:
            if col in numeric_cols:
                cols.append(pd.to_numeric(df[col], errors='coerce').to_numpy().astype(float))
            else:
                cols.append(np.full(len(df), np.nan))
        self.data = np.column_stack(cols) if cols else np.empty((0, 0))

    def _load_csv(self):
        sep = self._sniff_sep()
        lines = []
        with open(self.filepath, encoding='utf-8', errors='replace') as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith(('#', '!')):
                    lines.append(s)
        if not lines:
            raise ValueError(f'{self.basename}: file is empty')
        reader = csv.reader(io.StringIO('\n'.join(lines)), delimiter=sep)
        rows = list(reader)
        if not rows:
            raise ValueError(f'{self.basename}: no data found')
        self.headers = [h.strip() for h in rows[0]]
        data_rows = []
        for row in rows[1:]:
            try:
                data_rows.append([float(v) for v in row])
            except (ValueError, TypeError):
                continue
        if not data_rows:
            raise ValueError(f'{self.basename}: no numeric rows found')
        self.data = np.array(data_rows)
        self.numeric_mask = [True] * len(self.headers)

    # ------------------------------------------------------------------

    @property
    def n_rows(self):
        return self.data.shape[0] if self.data is not None else 0

    @property
    def n_cols(self):
        return self.data.shape[1] if self.data is not None else 0

    def x_col_idx(self):
        for i, r in enumerate(self.col_roles):
            if r == ColumnRole.X:
                return i
        return 0

    def cols_by_role(self, *roles):
        return [i for i, r in enumerate(self.col_roles) if r in roles]

    def col_data(self, idx):
        return self.data[:, idx]

    def summary(self):
        x_i = self.x_col_idx()
        x   = self.col_data(x_i)
        unit = extract_unit(self.headers[x_i])
        return (f'{self.basename}  '
                f'[{self.n_rows} pts | X: {x.min():.4g}–{x.max():.4g} {unit}]')


# ---------------------------------------------------------------------------
# Plot Canvas
# ---------------------------------------------------------------------------

class PlotCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas for general-purpose data plotting."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax   = None
        self._ax2 = None         # twin axis (dual-axis mode)
        self._hover_ann = None
        self.mpl_connect('motion_notify_event', self._on_hover)
        self._show_placeholder()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _clear_fig(self):
        self.fig.clear()
        self._hover_ann = None
        self._ax2       = None

    def _show_placeholder(self):
        self._clear_fig()
        self.ax = self.fig.add_subplot(111)
        self.ax.text(
            0.5, 0.5, 'Load a data file to begin',
            transform=self.ax.transAxes, ha='center', va='center',
            fontsize=14, color=NatureColors.TEXT_SECONDARY, style='italic',
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for sp in self.ax.spines.values():
            sp.set_visible(False)
        self.draw()

    def _apply_x_log(self, log_x):
        if log_x:
            self.ax.set_xscale('log')

    def _style_single(self, title, xlabel, ylabel):
        self.ax.set_title(title, pad=10)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.ax.set_facecolor('#F5F5F5')
        if self.ax.get_lines():
            self.ax.legend(loc='best', frameon=True)
        self.fig.tight_layout()

    # ------------------------------------------------------------------
    # X preparation
    # ------------------------------------------------------------------

    @staticmethod
    def _scale_x(x_raw, x_header):
        """Return (x_scaled, axis_label) with frequency auto-scaling."""
        unit = extract_unit(x_header)
        base = re.sub(r'[\[\(][^\]\)]*[\]\)]', '', x_header).strip() or x_header
        if is_freq_column(x_header):
            x_scaled, best_unit = auto_freq_scale(x_raw)
            return x_scaled, f'{base} ({best_unit})'
        label = f'{base} ({unit})' if unit else base
        return x_raw, label

    # ------------------------------------------------------------------
    # Public plot methods
    # ------------------------------------------------------------------

    def plot_columns(self, files, x_overrides, col_visible,
                     role_filter=None, title='', log_x=False, log_y=False):
        """
        Single-axis plot. Draws all visible columns that pass *role_filter*.
        role_filter: set of ColumnRole strings, or None (no filtering).
        """
        self._clear_fig()
        self.ax = self.fig.add_subplot(111)

        trace_idx  = 0
        x_label    = ''
        y_units    = set()

        for file_idx, df in enumerate(files):
            x_idx   = x_overrides.get(df.filepath, df.x_col_idx())
            x_scaled, xl = self._scale_x(df.col_data(x_idx), df.headers[x_idx])
            if not x_label:
                x_label = xl

            for col_idx in range(df.n_cols):
                if col_idx == x_idx:
                    continue
                role = df.col_roles[col_idx]
                if role == ColumnRole.SKIP:
                    continue
                if role_filter is not None and role not in role_filter:
                    continue
                if not col_visible.get((df.filepath, col_idx), True):
                    continue

                y     = df.col_data(col_idx)
                color = NatureColors.get_color(trace_idx)
                ls    = NatureColors.get_linestyle(file_idx)
                lbl   = f'{df.basename} – {df.headers[col_idx]}'
                self.ax.plot(x_scaled, y, color=color, linestyle=ls,
                             linewidth=1.8, label=lbl)
                u = extract_unit(df.headers[col_idx])
                if u:
                    y_units.add(u)
                trace_idx += 1

        if log_x:
            self.ax.set_xscale('log')
        if log_y:
            self.ax.set_yscale('log')

        y_label = '(' + ', '.join(sorted(y_units)) + ')' if y_units else ''
        self._style_single(title, x_label, y_label)
        self.draw()

    def plot_dual_axis(self, files, x_overrides, col_visible, log_x=False):
        """
        Dual-axis plot: magnitude columns on left Y, phase columns on right Y.
        """
        self._clear_fig()
        self.ax   = self.fig.add_subplot(111)
        self._ax2 = self.ax.twinx()
        self._ax2.set_facecolor('none')   # transparent so ax bg shows

        trace_idx  = 0
        x_label    = ''
        mag_units  = set()
        phase_units = set()

        for file_idx, df in enumerate(files):
            x_idx    = x_overrides.get(df.filepath, df.x_col_idx())
            x_scaled, xl = self._scale_x(df.col_data(x_idx), df.headers[x_idx])
            if not x_label:
                x_label = xl

            for col_idx in range(df.n_cols):
                if col_idx == x_idx:
                    continue
                role = df.col_roles[col_idx]
                if role not in (ColumnRole.MAGNITUDE, ColumnRole.PHASE):
                    continue
                if not col_visible.get((df.filepath, col_idx), True):
                    continue

                y     = df.col_data(col_idx)
                color = NatureColors.get_color(trace_idx)
                ls    = NatureColors.get_linestyle(file_idx)
                lbl   = f'{df.basename} – {df.headers[col_idx]}'

                if role == ColumnRole.MAGNITUDE:
                    self.ax.plot(x_scaled, y, color=color, linestyle=ls,
                                 linewidth=1.8, label=lbl)
                    u = extract_unit(df.headers[col_idx])
                    if u:
                        mag_units.add(u)
                else:
                    self._ax2.plot(x_scaled, y, color=color, linestyle=ls,
                                   linewidth=1.8, label=lbl, alpha=0.75)
                    u = extract_unit(df.headers[col_idx])
                    if u:
                        phase_units.add(u)

                trace_idx += 1

        if log_x:
            self.ax.set_xscale('log')
            self._ax2.set_xscale('log')

        # Labels
        self.ax.set_xlabel(x_label)
        mag_u   = ', '.join(sorted(mag_units))
        phase_u = ', '.join(sorted(phase_units))
        self.ax.set_ylabel(f'Magnitude ({mag_u})' if mag_u else 'Magnitude')
        self._ax2.set_ylabel(f'Phase ({phase_u})' if phase_u else 'Phase')

        self.ax.set_title('Magnitude + Phase', pad=10)
        self.ax.spines['top'].set_visible(False)
        self.ax.set_facecolor('#F5F5F5')

        # Combined legend
        h1, l1 = self.ax.get_legend_handles_labels()
        h2, l2 = self._ax2.get_legend_handles_labels()
        if h1 or h2:
            self.ax.legend(h1 + h2, l1 + l2, loc='best', frameon=True)

        self.fig.tight_layout()
        self.draw()

    def show_placeholder(self):
        self._show_placeholder()

    # ------------------------------------------------------------------
    # Hover tooltip
    # ------------------------------------------------------------------

    def _on_hover(self, event):
        axes = [a for a in [self.ax, self._ax2] if a is not None]
        if not axes or event.inaxes not in axes:
            self._hide_hover()
            return

        THRESH = 20
        best_dist = THRESH + 1
        best_x = best_y = best_label = best_color = None

        for ax in axes:
            xmin, xmax = ax.get_xlim()
            for ln in ax.lines:
                xd, yd = ln.get_xdata(), ln.get_ydata()
                if xd is None or len(xd) <= 2:
                    continue
                lbl = ln.get_label() or ''
                if lbl.startswith('_'):
                    continue
                xd = np.asarray(xd, dtype=float)
                yd = np.asarray(yd, dtype=float)
                vis = (xd >= xmin) & (xd <= xmax)
                if not vis.any():
                    continue
                xv, yv = xd[vis], yd[vis]
                pts = ax.transData.transform(np.column_stack([xv, yv]))
                dists = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
                idx = int(np.argmin(dists))
                if dists[idx] < best_dist:
                    best_dist  = dists[idx]
                    best_x     = xv[idx]
                    best_y     = yv[idx]
                    best_label = lbl
                    best_color = ln.get_color()

        if best_x is None:
            self._hide_hover()
            return

        xl    = self.ax.get_xlabel() if self.ax else ''
        text  = f'{best_x:.5g}  [{xl}]\n{best_y:.5g}'
        if best_label and not best_label.startswith('_'):
            text = best_label + '\n' + text
        self._show_hover(best_x, best_y, text, best_color or '#555555')

    def _show_hover(self, x, y, text, color):
        if self.ax is None:
            return
        if self._hover_ann is None:
            self._hover_ann = self.ax.annotate(
                text, xy=(x, y), xytext=(12, 12),
                textcoords='offset points', fontsize=8, family='monospace',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                          edgecolor=color, alpha=0.93, linewidth=1.2),
                zorder=20,
            )
        else:
            self._hover_ann.set_text(text)
            self._hover_ann.xy = (x, y)
            self._hover_ann.get_bbox_patch().set_edgecolor(color)
            self._hover_ann.set_visible(True)
        self.draw_idle()

    def _hide_hover(self):
        if self._hover_ann is not None and self._hover_ann.get_visible():
            self._hover_ann.set_visible(False)
            self.draw_idle()


# ---------------------------------------------------------------------------
# File List Widget
# ---------------------------------------------------------------------------

class FileListWidget(QListWidget):
    selection_updated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._files = {}   # item_text -> DataFile
        self.setSelectionMode(QListWidget.ExtendedSelection)
        self.itemSelectionChanged.connect(self.selection_updated)
        self.setAlternatingRowColors(True)
        self.setStyleSheet("""
            QListWidget {
                border: 1px solid #D0D0D0; border-radius: 3px;
                background-color: white; font-size: 10pt;
            }
            QListWidget::item { padding: 4px 6px; }
            QListWidget::item:selected { background-color: #3C5488; color: white; }
            QListWidget::item:alternate { background-color: #F8F8F8; }
        """)

    def add_file(self, filepath):
        try:
            df = DataFile(filepath)
        except Exception as e:
            return False, str(e)
        key = df.summary()
        if key in self._files:
            key = f'{key} [{filepath}]'
        self._files[key] = df
        item = QListWidgetItem(key)
        item.setToolTip(filepath)
        self.addItem(item)
        item.setSelected(True)
        return True, ''

    def remove_selected(self):
        for item in self.selectedItems():
            self._files.pop(item.text(), None)
            self.takeItem(self.row(item))

    def get_selected_files(self):
        out = []
        for item in self.selectedItems():
            df = self._files.get(item.text())
            if df is not None:
                out.append(df)
        return out


# ---------------------------------------------------------------------------
# Column Selector Widget
# ---------------------------------------------------------------------------

class ColumnSelectorWidget(QGroupBox):
    """
    Sidebar panel:
      • Combo box to pick the X column.
      • Checkboxes for each plottable Y column, tagged [M] / [φ] / [?].
    """
    changed = Signal()

    _ROLE_TAG = {
        ColumnRole.MAGNITUDE: '[M]',
        ColumnRole.PHASE:     '[φ]',
        ColumnRole.OTHER:     '[?]',
    }

    def __init__(self, parent=None):
        super().__init__('Columns', parent)
        outer = QVBoxLayout(self)
        outer.setSpacing(6)
        outer.setContentsMargins(6, 14, 6, 6)

        # X column selector
        x_row = QHBoxLayout()
        x_row.addWidget(QLabel('X axis:'))
        self.x_combo = QComboBox()
        self.x_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        x_row.addWidget(self.x_combo)
        outer.addLayout(x_row)

        # Y checkboxes in a scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMaximumHeight(260)
        self._y_container = QWidget()
        self._y_layout = QVBoxLayout(self._y_container)
        self._y_layout.setSpacing(2)
        self._y_layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(self._y_container)
        outer.addWidget(scroll)

        self._checkboxes = []   # [(QCheckBox, filepath, col_idx)]
        self._x_items    = []   # [(filepath, col_idx)] mirroring x_combo entries

        self.x_combo.currentIndexChanged.connect(self._emit_changed)
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 10pt;
                border: 1px solid #D0D0D0; border-radius: 3px;
                margin-top: 8px; padding-top: 14px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QCheckBox { font-size: 9pt; spacing: 3px; }
            QComboBox  { font-size: 9pt; }
            QLabel     { font-size: 9pt; font-weight: normal; }
        """)

    def update_for_files(self, files):
        prev_visible = {(fp, ci): cb.isChecked() for cb, fp, ci in self._checkboxes}
        prev_x = self.get_x_overrides()

        # Clear checkboxes
        for cb, _, _ in self._checkboxes:
            try:
                cb.stateChanged.disconnect(self._emit_changed)
            except Exception:
                pass
            self._y_layout.removeWidget(cb)
            cb.deleteLater()
        self._checkboxes.clear()

        self.x_combo.blockSignals(True)
        self.x_combo.clear()
        self._x_items.clear()

        for df in files:
            for col_idx, header in enumerate(df.headers):
                role = df.col_roles[col_idx]
                label = f'{df.basename}: {header}'
                if role == ColumnRole.X:
                    self.x_combo.addItem(label)
                    self._x_items.append((df.filepath, col_idx))
                elif role != ColumnRole.SKIP:
                    tag = self._ROLE_TAG.get(role, '[?]')
                    cb = QCheckBox(f'{tag} {label}')
                    cb.setToolTip(
                        f'File: {df.basename}\n'
                        f'Column {col_idx}: {header}\n'
                        f'Role: {ColumnRole.LABELS.get(role, role)}'
                    )
                    cb.setChecked(prev_visible.get((df.filepath, col_idx), True))
                    cb.stateChanged.connect(self._emit_changed)
                    self._y_layout.addWidget(cb)
                    self._checkboxes.append((cb, df.filepath, col_idx))

        # Restore X selection if possible
        for idx, (fp, ci) in enumerate(self._x_items):
            if prev_x.get(fp) == ci:
                self.x_combo.setCurrentIndex(idx)
                break

        self.x_combo.blockSignals(False)

    def get_x_overrides(self):
        """Return {filepath: col_idx} for the currently chosen X column."""
        idx = self.x_combo.currentIndex()
        if 0 <= idx < len(self._x_items):
            fp, ci = self._x_items[idx]
            return {fp: ci}
        return {}

    def get_col_visible(self):
        """Return {(filepath, col_idx): bool}."""
        return {(fp, ci): cb.isChecked() for cb, fp, ci in self._checkboxes}

    def _emit_changed(self, *_):
        self.changed.emit()


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class PlotterApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('General Data Plotter')
        self.resize(1200, 750)
        self.setAcceptDrops(True)

        self._log_x   = False
        self._log_y   = False
        self._tab_map = []   # [(label, role_spec)]  role_spec: set|'both'|None

        NatureColors.apply_matplotlib_defaults()
        self._build_ui()
        self._build_toolbar()
        self._connect_signals()
        self._update_status('Ready. Open or drag-and-drop CSV / TSV / TXT files.')

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        ml = QHBoxLayout(central)
        ml.setContentsMargins(6, 6, 6, 6)
        ml.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)

        # ---- Sidebar ----
        sidebar = QWidget()
        sidebar.setMinimumWidth(240)
        sidebar.setMaximumWidth(370)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(6)

        lbl = QLabel('Loaded Files')
        lbl.setStyleSheet('font-weight: bold; font-size: 10pt; color: #333;')
        sl.addWidget(lbl)

        self.file_list = FileListWidget()
        sl.addWidget(self.file_list, stretch=1)

        btn_row = QHBoxLayout()
        self.btn_add = QPushButton('Add Files…')
        self.btn_add.setStyleSheet(f"""
            QPushButton {{
                background-color: {NatureColors.GREEN}; color: white;
                border: none; border-radius: 3px;
                padding: 5px 10px; font-weight: bold; font-size: 9pt;
            }}
            QPushButton:hover {{ background-color: #008070; }}
        """)
        self.btn_remove = QPushButton('Remove')
        self.btn_remove.setStyleSheet("""
            QPushButton {
                background-color: #E0E0E0; color: #333;
                border: none; border-radius: 3px; padding: 5px 10px; font-size: 9pt;
            }
            QPushButton:hover { background-color: #D0D0D0; }
        """)
        btn_row.addWidget(self.btn_add)
        btn_row.addWidget(self.btn_remove)
        sl.addLayout(btn_row)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet('color: #D0D0D0;')
        sl.addWidget(sep)

        self.col_selector = ColumnSelectorWidget()
        sl.addWidget(self.col_selector)
        sl.addStretch()

        # ---- Plot area ----
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 4, 4, 4)
        rl.setSpacing(2)

        self.tab_bar = QTabBar()
        self.tab_bar.setStyleSheet(f"""
            QTabBar::tab {{
                padding: 6px 18px; margin-right: 2px;
                border: 1px solid #D0D0D0; border-bottom: none;
                border-top-left-radius: 4px; border-top-right-radius: 4px;
                background: #F0F0F0; font-size: 9pt;
            }}
            QTabBar::tab:selected {{
                background: white;
                border-bottom: 2px solid {NatureColors.BLUE};
                font-weight: bold; color: {NatureColors.BLUE};
            }}
            QTabBar::tab:hover {{ background: #E8E8E8; }}
        """)
        rl.addWidget(self.tab_bar)

        self.canvas = PlotCanvas()
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        rl.addWidget(self.canvas, stretch=1)

        nav = NavigationToolbar2QT(self.canvas, right)
        rl.addWidget(nav)

        splitter.addWidget(sidebar)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 930])
        ml.addWidget(splitter)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _build_toolbar(self):
        tb = QToolBar('Main')
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(tb)

        act_open = QAction('Open Files…', self)
        act_open.setShortcut('Ctrl+O')
        act_open.triggered.connect(self._open_files)
        tb.addAction(act_open)

        tb.addSeparator()

        self.act_log_x = QAction('Log X', self)
        self.act_log_x.setCheckable(True)
        self.act_log_x.setToolTip('Toggle logarithmic X axis')
        self.act_log_x.toggled.connect(self._on_log_x)
        tb.addAction(self.act_log_x)

        self.act_log_y = QAction('Log Y', self)
        self.act_log_y.setCheckable(True)
        self.act_log_y.setToolTip('Toggle logarithmic Y axis (single-axis modes only)')
        self.act_log_y.toggled.connect(self._on_log_y)
        tb.addAction(self.act_log_y)

    def _connect_signals(self):
        self.btn_add.clicked.connect(self._open_files)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.file_list.selection_updated.connect(self._on_files_changed)
        self.col_selector.changed.connect(self._refresh_plot)
        self.tab_bar.currentChanged.connect(self._refresh_plot)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Open Data Files', '',
            'Data Files (*.csv *.tsv *.txt *.dat *.log);;All Files (*)',
        )
        for p in paths:
            ok, err = self.file_list.add_file(p)
            if not ok:
                QMessageBox.warning(self, 'Load Error',
                                    f'Failed to load:\n{p}\n\n{err}')
        if paths:
            self._on_files_changed()

    def _remove_selected(self):
        self.file_list.remove_selected()
        self._on_files_changed()

    def _on_log_x(self, state):
        self._log_x = state
        self._refresh_plot()

    def _on_log_y(self, state):
        self._log_y = state
        self._refresh_plot()

    def _on_files_changed(self):
        files = self.file_list.get_selected_files()
        self.col_selector.update_for_files(files)
        self._update_tabs(files)

        # Auto-enable log X when frequency spans > 2 decades
        if files:
            df    = files[0]
            x_idx = df.x_col_idx()
            x     = df.col_data(x_idx)
            if is_freq_column(df.headers[x_idx]) and suggest_log_x(x):
                self.act_log_x.blockSignals(True)
                self.act_log_x.setChecked(True)
                self.act_log_x.blockSignals(False)
                self._log_x = True

        self._refresh_plot()

    def _update_tabs(self, files):
        """Rebuild tab bar based on detected column roles in selected files."""
        has_mag   = any(df.cols_by_role(ColumnRole.MAGNITUDE) for df in files)
        has_phase = any(df.cols_by_role(ColumnRole.PHASE)     for df in files)

        prev_label = (self.tab_bar.tabText(self.tab_bar.currentIndex())
                      if self.tab_bar.count() else '')

        new_map = []
        if has_mag:
            new_map.append(('Magnitude', {ColumnRole.MAGNITUDE}))
        if has_phase:
            new_map.append(('Phase',     {ColumnRole.PHASE}))
        if has_mag and has_phase:
            new_map.append(('Mag + Phase', 'both'))
        new_map.append(('All Columns', None))

        self._tab_map = new_map

        self.tab_bar.blockSignals(True)
        while self.tab_bar.count():
            self.tab_bar.removeTab(0)
        for label, _ in self._tab_map:
            self.tab_bar.addTab(label)

        # Restore tab by label if possible, else prefer Mag+Phase or first
        restored = False
        for i, (label, _) in enumerate(self._tab_map):
            if label == prev_label:
                self.tab_bar.setCurrentIndex(i)
                restored = True
                break
        if not restored:
            # Default: Mag+Phase if available, else first tab
            for i, (label, _) in enumerate(self._tab_map):
                if label == 'Mag + Phase':
                    self.tab_bar.setCurrentIndex(i)
                    restored = True
                    break
            if not restored:
                self.tab_bar.setCurrentIndex(0)

        self.tab_bar.blockSignals(False)

    def _refresh_plot(self):
        files = self.file_list.get_selected_files()
        if not files:
            self.canvas.show_placeholder()
            self._update_status('No files selected.')
            return

        tab_idx = self.tab_bar.currentIndex()
        if tab_idx < 0 or tab_idx >= len(self._tab_map):
            self.canvas.show_placeholder()
            return

        tab_label, role_spec = self._tab_map[tab_idx]
        x_overrides = self.col_selector.get_x_overrides()
        col_visible  = self.col_selector.get_col_visible()

        if role_spec == 'both':
            self.canvas.plot_dual_axis(
                files, x_overrides, col_visible, log_x=self._log_x,
            )
        else:
            self.canvas.plot_columns(
                files, x_overrides, col_visible,
                role_filter=role_spec,
                title=tab_label,
                log_x=self._log_x,
                log_y=self._log_y,
            )

        total_pts = sum(df.n_rows for df in files)
        self._update_status(
            f'{len(files)} file(s) | {total_pts} rows | Tab: {tab_label} | '
            f'Log X: {"on" if self._log_x else "off"}  '
            f'Log Y: {"on" if self._log_y else "off"}'
        )

    # ------------------------------------------------------------------
    # Drag-and-drop
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path):
                ok, err = self.file_list.add_file(path)
                if not ok:
                    QMessageBox.warning(self, 'Load Error',
                                        f'Failed to load:\n{path}\n\n{err}')
        self._on_files_changed()

    def _update_status(self, msg):
        self.status_bar.showMessage(msg)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    palette = app.palette()
    palette.setColor(palette.Window,          QColor(NatureColors.BG_LIGHT))
    palette.setColor(palette.WindowText,      QColor(NatureColors.TEXT))
    palette.setColor(palette.Base,            QColor('#FFFFFF'))
    palette.setColor(palette.AlternateBase,   QColor('#F8F8F8'))
    palette.setColor(palette.Highlight,       QColor(NatureColors.BLUE))
    palette.setColor(palette.HighlightedText, QColor('#FFFFFF'))
    app.setPalette(palette)

    window = PlotterApp()

    # Pre-load files passed on the command line
    for arg in sys.argv[1:]:
        if os.path.isfile(arg):
            ok, err = window.file_list.add_file(arg)
            if not ok:
                print(f'Warning: {arg}: {err}', file=sys.stderr)
    if len(sys.argv) > 1:
        window._on_files_changed()

    window.show()
    sys.exit(app.exec_() if hasattr(app, 'exec_') else app.exec())


if __name__ == '__main__':
    main()
