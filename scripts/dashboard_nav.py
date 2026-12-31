"""Dashboard navigation model (pure Python, no Streamlit import, so it is unit-testable).

Five numbered main tabs, one per roadmap step. Steps 2 and 5 hold several views, chosen with a pill
selector (`st.segmented_control`) and rendered lazily by app.py (only the active view runs).

- Labels: MAIN_TABS, TAB_VIEWS, VIEW_KEYS (session-state keys of the pill selectors).
- Headers: step_header_text(tab) -> "Step 2 of 5 · DNA / RNA Methylation".
- Backward compatibility: resolve_tab(label) maps a tab label persisted by an older version (emoji labels,
  or the 8-tab emoji-free scheme) to (main tab, view or None).
- Pill guard: valid_view(value, last, views) never returns None (deselection / stale labels).
- Footer targets: next_targets(tab, view).
"""

TAB_PIPELINE = "1 · Pipeline"
TAB_METHYLATION = "2 · DNA / RNA Methylation"
TAB_CANDIDATE = "3 · Candidate Explorer"
TAB_MUNGE = "4 · Munge Sumstats"
TAB_LDSC = "5 · Heritability & Genetic Correlations"
MAIN_TABS = [TAB_PIPELINE, TAB_METHYLATION, TAB_CANDIDATE, TAB_MUNGE, TAB_LDSC]

VIEW_DNA = "DNA Methylation"
VIEW_RNA = "RNA Methylation"
VIEW_MULTI = "Multi-Omics Overlap"
VIEW_H2 = "Heritability (h²)"
VIEW_RG = "Genetic Correlations (rg)"
TAB_VIEWS = {  # first view = default
    TAB_METHYLATION: [VIEW_DNA, VIEW_RNA, VIEW_MULTI],
    TAB_LDSC: [VIEW_H2, VIEW_RG],
}
VIEW_KEYS = {TAB_METHYLATION: "methylation_view", TAB_LDSC: "ldsc_view"}

ROADMAP = [  # (step, card title, tab)
    (1, "Select Sumstats", TAB_PIPELINE),
    (2, "DNA / RNA Methylation", TAB_METHYLATION),
    (3, "Candidate Explorer", TAB_CANDIDATE),
    (4, "Munge Sumstats", TAB_MUNGE),
    (5, "Heritability & Genetic Correlations", TAB_LDSC),
]

# Labels persisted by earlier versions -> (main tab, view)
LEGACY_TABS = {
    # 8 emoji-free tabs (c9039df .. f97e265)
    "1 · Pipeline": (TAB_PIPELINE, None),
    "2 · DNA Methylation": (TAB_METHYLATION, VIEW_DNA),
    "2 · RNA Methylation": (TAB_METHYLATION, VIEW_RNA),
    "2 · Multi-Omics Overlap": (TAB_METHYLATION, VIEW_MULTI),
    "2 · Candidate Explorer": (TAB_CANDIDATE, None),
    "3 · Munge Sumstats": (TAB_MUNGE, None),
    "4 · Heritability (h²)": (TAB_LDSC, VIEW_H2),
    "4 · Genetic Correlations (rg)": (TAB_LDSC, VIEW_RG),
    # emoji tabs (8b40399 .. c9039df)
    "1 · 🚀 Pipeline": (TAB_PIPELINE, None),
    "2 · 🧬 DNA Methylation": (TAB_METHYLATION, VIEW_DNA),
    "2 · 🔬 RNA Methylation": (TAB_METHYLATION, VIEW_RNA),
    "2 · 🔗 Multi-Omics Overlap": (TAB_METHYLATION, VIEW_MULTI),
    "2 · 🎯 Candidate Explorer": (TAB_CANDIDATE, None),
    "3 · 🧹 Munge Sumstats": (TAB_MUNGE, None),
    "4 · 🌱 Heritability (h²)": (TAB_LDSC, VIEW_H2),
    "4 · 📊 Genetic Correlations (rg)": (TAB_LDSC, VIEW_RG),
}
# Fallback for other variants: a distinctive name fragment (checked in this order)
_NAME_HINTS = [
    ("Candidate Explorer", (TAB_CANDIDATE, None)),
    ("Multi-Omics", (TAB_METHYLATION, VIEW_MULTI)),
    ("RNA Methylation", (TAB_METHYLATION, VIEW_RNA)),
    ("DNA Methylation", (TAB_METHYLATION, VIEW_DNA)),
    ("Munge", (TAB_MUNGE, None)),
    ("Genetic Correlation", (TAB_LDSC, VIEW_RG)),
    ("Heritability", (TAB_LDSC, VIEW_H2)),
    ("Pipeline", (TAB_PIPELINE, None)),
]


def tab_step(tab: str) -> int:
    return MAIN_TABS.index(tab) + 1


def tab_name(tab: str) -> str:
    """'2 · DNA / RNA Methylation' -> 'DNA / RNA Methylation'."""
    return tab.split(" · ", 1)[-1]


def step_header_text(tab: str) -> str:
    return f"Step {tab_step(tab)} of {len(MAIN_TABS)} · {tab_name(tab)}"


def resolve_tab(label) -> tuple:
    """(main tab, view or None) for any label: current, legacy, or unknown (-> Pipeline)."""
    label = str(label or "")
    if label in MAIN_TABS:
        return label, None
    if label in LEGACY_TABS:
        return LEGACY_TABS[label]
    return next((target for hint, target in _NAME_HINTS if hint in label), (TAB_PIPELINE, None))


def valid_view(value, last, views) -> str:
    """Pill guard: the selected view if valid, else the last valid one, else the default (first)."""
    if value in views:
        return value
    return last if last in views else views[0]


def next_targets(tab: str, view=None) -> tuple:
    """Footer targets: (next view of the same tab or None, next roadmap step (step, title, tab) or None)."""
    views = TAB_VIEWS.get(tab, [])
    within = None
    if view in views and views.index(view) + 1 < len(views):
        within = views[views.index(view) + 1]
    step = tab_step(tab)
    return within, (ROADMAP[step] if step < len(ROADMAP) else None)
