"""
UI Design Tokens & Component Helpers (Routed Design System - Enhanced V2)
Bright, Clean, Royal Blue (#2347B5), Warm Amber Accent (#F59E0B), White Cards, Stepper, Micro-interactions.
"""

GLOBAL_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200" />

<style>
/* CSS Variables & 60-30-10 Design Tokens */
:root {
    --primary: #2347B5;
    --primary-hover: #1B3A99;
    --primary-soft: #E8EEFB;
    --primary-gradient: linear-gradient(135deg, #1E3A8A 0%, #2347B5 60%, #3B82F6 100%);
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --border: #E5E9F2;
    --border-hover: #CBD5E1;
    --text: #1B2559;
    --text-secondary: #475569;
    --muted: #64748B;
    --accent: #F59E0B;
    --accent-hover: #D97706;
    --accent-soft: #FEF3C7;
    --success: #16A34A;
    --success-soft: #DCFCE7;
    --danger: #DC2626;
    --danger-soft: #FEE2E2;
    --info: #0284C7;
    --info-soft: #E0F2FE;
    --shadow-sm: 0 1px 2px rgba(16, 24, 40, 0.05);
    --shadow-md: 0 4px 6px -1px rgba(16, 24, 40, 0.08), 0 2px 4px -2px rgba(16, 24, 40, 0.04);
    --shadow-lg: 0 10px 15px -3px rgba(16, 24, 40, 0.08), 0 4px 6px -4px rgba(16, 24, 40, 0.03);
}

/* Global Reset & Typography */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text) !important;
    background-color: var(--bg) !important;
    -webkit-font-smoothing: antialiased;
}

h1 {
    font-size: 28px !important;
    font-weight: 700 !important;
    color: var(--text) !important;
    letter-spacing: -0.025em !important;
    line-height: 1.25 !important;
    margin-bottom: 0.25rem !important;
}

h2 {
    font-size: 20px !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    letter-spacing: -0.015em !important;
    line-height: 1.3 !important;
    margin-bottom: 0.25rem !important;
}

h3 {
    font-size: 16px !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    line-height: 1.4 !important;
    margin-bottom: 0.25rem !important;
}

p, span, label, div {
    font-size: 14px;
    font-weight: 400;
    line-height: 1.5;
}

/* Hide Default Streamlit Chrome */
#MainMenu {visibility: hidden !important;}
footer {visibility: hidden !important;}
header[data-testid="stHeader"] {background-color: transparent !important;}
.stDeployButton {display: none !important;}
[data-testid="stToolbar"] {display: none !important;}

/* Material Symbol Helper */
.material-symbols-outlined {
    font-family: 'Material Symbols Outlined' !important;
    font-weight: normal;
    font-style: normal;
    font-size: 19px;
    line-height: 1;
    letter-spacing: normal;
    text-transform: none;
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    user-select: none;
}

/* Layout Container */
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 3rem !important;
    max-width: 1200px !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
    padding-top: 0.75rem !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 0.5rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

/* Sidebar Logo Header */
.sidebar-logo-container {
    padding: 0.5rem 0.25rem 1rem 0.25rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
    text-align: center;
}
.sidebar-logo-img {
    max-width: 170px;
    height: auto;
    border-radius: 8px;
    margin-bottom: 6px;
}
.sidebar-logo-tagline {
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    letter-spacing: 0.02em;
}

/* Sidebar Mini Progress Profile Card */
.sidebar-user-card {
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 1.25rem;
}
.sidebar-user-name {
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.sidebar-progress-bar-bg {
    background: #E2E8F0;
    border-radius: 9999px;
    height: 6px;
    width: 100%;
    margin-top: 6px;
    overflow: hidden;
}
.sidebar-progress-bar-fill {
    background: var(--primary);
    height: 100%;
    border-radius: 9999px;
    transition: width 300ms ease;
}

/* Sidebar Radio Navigation Override */
div[data-testid="stRadio"] > div {
    gap: 3px !important;
}
div[data-testid="stRadio"] label {
    padding: 9px 14px !important;
    border-radius: 10px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    transition: all 150ms ease-in-out !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    margin-bottom: 2px !important;
    border: 1px solid transparent !important;
}
div[data-testid="stRadio"] label:hover {
    background-color: #F1F4FB !important;
    color: var(--primary) !important;
    transform: translateX(2px);
}
div[data-testid="stRadio"] label[data-checked="true"],
div[data-testid="stRadio"] label:has(input:checked) {
    background-color: var(--primary-soft) !important;
    color: var(--primary) !important;
    font-weight: 600 !important;
    border-color: rgba(35, 71, 181, 0.15) !important;
}
div[data-testid="stRadio"] input[type="radio"],
div[data-testid="stRadio"] [data-testid="stWidgetLabel"] {
    display: none !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

/* Sidebar Nav Item Icons via Material Symbols */
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(1)::before {
    content: 'person';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(2)::before {
    content: 'work';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(3)::before {
    content: 'route';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(4)::before {
    content: 'badge';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(5)::before {
    content: 'psychology';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(6)::before {
    content: 'analytics';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(7)::before {
    content: 'play_circle';
    font-family: 'Material Symbols Outlined' !important;
    font-size: 19px !important;
    line-height: 1 !important;
    color: inherit !important;
}

/* Top App Bar */
.top-nav-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.25rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
}
.search-mockup {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 14px;
    width: 320px;
    color: var(--muted);
    font-size: 13px;
    box-shadow: var(--shadow-sm);
}
.search-mockup input {
    border: none;
    outline: none;
    background: transparent;
    width: 100%;
    color: var(--text);
    font-size: 13px;
    font-family: inherit;
}
.top-action-icons {
    display: flex;
    align-items: center;
    gap: 8px;
}
.icon-button {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    cursor: pointer;
    box-shadow: var(--shadow-sm);
    transition: all 150ms ease;
}
.icon-button:hover {
    border-color: var(--primary);
    color: var(--primary);
}

/* Page Header Block */
.page-header-block {
    margin-bottom: 1.5rem;
}
.page-header-title {
    font-size: 26px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.02em;
    margin-bottom: 4px;
}
.page-header-subtitle {
    font-size: 14px;
    color: var(--muted);
    margin: 0;
}

/* Stepper Wizard Styling */
.stepper-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.5rem;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 16px;
    box-shadow: var(--shadow-sm);
}
.step-item {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 500;
    color: var(--muted);
}
.step-item.active {
    color: var(--primary);
    font-weight: 600;
}
.step-item.done {
    color: var(--success);
}
.step-number {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 600;
    background: #F1F5F9;
    color: var(--muted);
}
.step-item.active .step-number {
    background: var(--primary);
    color: #FFFFFF;
}
.step-item.done .step-number {
    background: var(--success);
    color: #FFFFFF;
}
.step-connector {
    flex: 1;
    height: 2px;
    background: #E2E8F0;
    margin: 0 12px;
}

/* Progress Completion Card */
.completion-banner {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: var(--shadow-sm);
}
.completion-info {
    display: flex;
    align-items: center;
    gap: 12px;
}
.completion-pct-badge {
    background: transparent;
    color: var(--primary);
    padding: 0;
    border-radius: 0;
    font-size: 20px;
    font-weight: 800;
}
.completion-tip {
    font-size: 13px;
    color: var(--muted);
}
.completion-tip b {
    color: var(--text);
}

/* Onboarding Checklist Grid */
.checklist-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 1.75rem;
}
@media (max-width: 992px) {
    .checklist-grid { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 600px) {
    .checklist-grid { grid-template-columns: 1fr; }
}
.checklist-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
    transition: all 150ms ease;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 130px;
}
.checklist-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
    border-color: var(--border-hover);
}
.checklist-card.highlight {
    border-color: var(--primary);
    background: #FAFBFD;
}
.checklist-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}
.checklist-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.35;
}
.checklist-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 10px;
    font-size: 12px;
    color: var(--muted);
}

/* Routed Surface Card */
.routed-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 1.25rem;
    transition: border-color 150ms ease;
}
.routed-card:hover {
    border-color: var(--border-hover);
}
.routed-card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
}
.routed-card-header h3 {
    margin: 0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}

/* Callout Info Card */
.routed-callout {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 1.25rem;
    display: flex;
    align-items: flex-start;
    gap: 12px;
    box-shadow: var(--shadow-sm);
}
.routed-callout p {
    margin: 0;
    color: var(--muted);
    font-size: 13.5px;
    line-height: 1.5;
}

/* Flat Semantic Status Labels (No Pill Boxes) */
.chip {
    display: inline-block;
    padding: 0;
    border-radius: 0;
    background: transparent;
    font-size: 12.5px;
    font-weight: 600;
    line-height: 1.4;
}
.chip-blue {
    background: transparent;
    color: var(--primary);
}
.chip-amber {
    background: transparent;
    color: #B45309;
}
.chip-red {
    background: transparent;
    color: var(--danger);
}
.chip-green {
    background: transparent;
    color: var(--success);
}
.skill-tag-flat {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 4px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    font-size: 12px;
    font-weight: 500;
    color: var(--text);
    margin: 2px 4px 2px 0;
}

/* Inputs, Textareas, Selectboxes */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    min-height: 42px !important;
    transition: all 150ms ease !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
    color: var(--text) !important;
    font-size: 14px !important;
    font-family: inherit !important;
}
div[data-baseweb="input"]:focus-within > div,
div[data-baseweb="select"]:focus-within > div,
div[data-baseweb="textarea"]:focus-within > div {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(35, 71, 181, 0.15) !important;
}
div[data-testid="stWidgetLabel"] label {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    margin-bottom: 3px !important;
}

/* Primary Button */
button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: var(--primary) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    height: 44px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    box-shadow: var(--shadow-sm) !important;
    transition: all 150ms ease !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--primary-hover) !important;
    transform: translateY(-1px);
    box-shadow: var(--shadow-md) !important;
}
button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Secondary Button */
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
    background-color: #FFFFFF !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    height: 44px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    box-shadow: var(--shadow-sm) !important;
    transition: all 150ms ease !important;
}
button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #F1F4FB !important;
    border-color: var(--primary) !important;
    color: var(--primary) !important;
}

/* Outline Button */
.btn-outline {
    background-color: transparent !important;
    color: var(--primary) !important;
    border: 1px solid var(--primary) !important;
    border-radius: 10px !important;
    padding: 7px 14px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    text-decoration: none !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    transition: all 150ms ease !important;
}
.btn-outline:hover {
    background-color: var(--primary-soft) !important;
}

/* Job Card Styling */
.job-item-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    box-shadow: var(--shadow-sm);
    transition: all 150ms ease;
}
.job-item-card:hover {
    border-color: var(--primary);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}
.job-avatar {
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: var(--primary-soft);
    color: var(--primary);
    font-weight: 700;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

/* Career Match Card */
.match-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: var(--shadow-sm);
    transition: all 150ms ease;
}
.match-card:hover {
    border-color: rgba(35, 71, 181, 0.4);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
}
.match-card-selected {
    border-color: var(--primary) !important;
    background-color: #FAFBFD !important;
    box-shadow: 0 0 0 1px var(--primary) !important;
}

/* Vertical Timeline */
.timeline-container {
    position: relative;
    padding-left: 36px;
    margin-top: 1rem;
    margin-bottom: 1.5rem;
}
.timeline-container::before {
    content: '';
    position: absolute;
    top: 12px;
    bottom: 12px;
    left: 13px;
    width: 2px;
    background-color: var(--border);
}
.timeline-item {
    position: relative;
    margin-bottom: 22px;
}
.timeline-item:last-child {
    margin-bottom: 0;
}
.timeline-node {
    position: absolute;
    left: -36px;
    top: 2px;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--surface);
}
.timeline-node.completed {
    background: var(--success);
    color: #FFFFFF;
}
.timeline-node.current {
    border: 3px solid var(--primary);
    background: #FFFFFF;
}
.timeline-node.upcoming {
    border: 2px solid var(--border);
    background: #FFFFFF;
}

/* KPI Card */
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    transition: all 150ms ease;
}
.kpi-card:hover {
    border-color: var(--border-hover);
    box-shadow: var(--shadow-md);
}
.kpi-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 26px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.15;
    margin-bottom: 6px;
}

/* Empty State */
.empty-state {
    text-align: center;
    padding: 48px 24px;
    background: var(--surface);
    border: 1.5px dashed var(--border);
    border-radius: 14px;
    margin-bottom: 1.5rem;
}
.empty-state-icon {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    background: var(--primary-soft);
    color: var(--primary);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 14px;
}
.empty-state h3 {
    margin-bottom: 6px !important;
    font-size: 18px !important;
}
.empty-state p {
    color: var(--muted);
    max-width: 460px;
    margin: 0 auto 18px auto;
    font-size: 13.5px;
}

/* Strategic Reveal Card (Momen Wow) */
.reveal-card {
    background: linear-gradient(135deg, #FAFBFD 0%, #EFF4FE 100%);
    border: 1px solid rgba(35, 71, 181, 0.2);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-sm);
}
.reveal-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 10px;
}
@media (max-width: 768px) {
    .reveal-grid { grid-template-columns: 1fr; }
}
.reveal-item {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13.5px;
}

/* Learning Resource Rows */
.skill-resource-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 11px 15px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 8px;
    transition: all 150ms ease;
}
.skill-resource-row:hover {
    border-color: var(--primary);
    box-shadow: var(--shadow-sm);
}

/* CV Full Display Card */
.cv-card-display {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    line-height: 1.65;
    font-size: 14px;
    color: var(--text);
    box-shadow: var(--shadow-sm);
}

/* Prompt Actions */
.prompt-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 7px 14px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
    color: var(--text);
    margin: 4px;
    transition: all 150ms ease;
    cursor: pointer;
    text-decoration: none;
}
.prompt-chip:hover {
    border-color: var(--primary);
    background: var(--primary-soft);
    color: var(--primary);
}

/* Interactive Demo Showcase Cards */
.demo-scenario-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    box-shadow: var(--shadow-sm);
    height: 100%;
    transition: all 150ms ease;
}
.demo-scenario-card.active {
    border-color: var(--primary);
    background: #F4F7FF;
}
.demo-io-panel {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 14px;
}
.demo-field-row {
    padding: 8px 0;
    border-bottom: 1px solid #F1F5F9;
}
.demo-field-row:last-child {
    border-bottom: none;
}
.demo-field-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 2px;
}
.demo-field-value {
    font-size: 13.5px;
    color: var(--text);
    line-height: 1.45;
}
</style>
"""

def icon_html(icon_name: str, size: int = 19, color: str = "inherit") -> str:
    """Render a Material Symbols Outlined icon."""
    return f'<span class="material-symbols-outlined" style="font-size: {size}px; color: {color};">{icon_name}</span>'

def chip_html(text: str, variant: str = "blue") -> str:
    """Render a pastel chip."""
    return f'<span class="chip chip-{variant}">{text}</span>'

def card_start(title: str, icon_name: str = "widgets", action_badge: str = "") -> str:
    """Return opening HTML for a rounded white card with header."""
    badge_markup = f'<span class="chip chip-blue" style="font-size: 11px;">{action_badge}</span>' if action_badge else ''
    return (
        f'<div class="routed-card">\n'
        f'<div class="routed-card-header" style="justify-content: space-between;">\n'
        f'<div style="display: flex; align-items: center; gap: 8px;">'
        f'{icon_html(icon_name, 20, "var(--primary)")}<h3>{title}</h3>'
        f'</div>\n'
        f'{badge_markup}\n'
        f'</div>\n'
    )

def card_end() -> str:
    """Return closing HTML for card."""
    return "</div>"

def callout_box(text: str, icon_name: str = "info") -> str:
    """Return HTML for a clean white callout box with uniform 1px border."""
    return (
        f'<div class="routed-callout">\n'
        f'{icon_html(icon_name, 22, "var(--primary)")}\n'
        f'<div><p>{text}</p></div>\n'
        f'</div>\n'
    )

def checklist_card_html(title: str, status_label: str, status_variant: str, est_time: str, is_locked: bool = False, is_highlight: bool = False) -> str:
    """Return HTML for onboarding checklist card with clean lock/action state."""
    h_cls = "highlight" if is_highlight else ""
    if is_locked:
        footer_icon = "lock"
        footer_text = "Terkunci"
    elif status_label == "Selesai":
        footer_icon = "check_circle"
        footer_text = "Selesai dituntaskan"
    else:
        footer_icon = "arrow_forward"
        footer_text = "Buka bagian ini"

    return (
        f'<div class="checklist-card {h_cls}">\n'
        f'<div>\n'
        f'<div class="checklist-top">\n'
        f'<span class="chip chip-{status_variant}">{status_label}</span>\n'
        f'<span style="font-size: 12px; color: var(--muted);">{est_time}</span>\n'
        f'</div>\n'
        f'<div class="checklist-title">{title}</div>\n'
        f'</div>\n'
        f'<div class="checklist-footer">\n'
        f'<span>{footer_text}</span>\n'
        f'<span class="material-symbols-outlined" style="font-size: 16px;">{footer_icon}</span>\n'
        f'</div>\n'
        f'</div>\n'
    )

def kpi_card_html(label: str, value: str, delta: str = None, delta_variant: str = "green") -> str:
    """Return HTML for clean KPI card."""
    delta_markup = f'<span class="chip chip-{delta_variant}">{delta}</span>' if delta else ""
    return (
        f'<div class="kpi-card">\n'
        f'<div class="kpi-label">{label}</div>\n'
        f'<div class="kpi-value">{value}</div>\n'
        f'<div>{delta_markup}</div>\n'
        f'</div>\n'
    )

def timeline_step_html(title: str, badge_text: str, desc: str, state: str = "upcoming") -> str:
    """Render a timeline item."""
    if state == "completed":
        icon_inner = '<span class="material-symbols-outlined" style="font-size: 16px;">check</span>'
    elif state == "current":
        icon_inner = '<div style="width: 8px; height: 8px; border-radius: 50%; background: var(--primary);"></div>'
    else:
        icon_inner = '<div style="width: 6px; height: 6px; border-radius: 50%; background: var(--border);"></div>'

    return (
        f'<div class="timeline-item">\n'
        f'<div class="timeline-node {state}">{icon_inner}</div>\n'
        f'<div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">\n'
        f'<span style="font-size: 15px; font-weight: 600; color: var(--text);">{title}</span>\n'
        f'<span class="chip chip-blue">{badge_text}</span>\n'
        f'</div>\n'
        f'<div style="font-size: 13px; color: var(--muted); line-height: 1.45;">{desc}</div>\n'
        f'</div>\n'
    )
