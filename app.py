"""
PHISHGUARD - Streamlit web app
Gradient Boosting-based phishing website detection (CST 9/L - Machine Learning)

Run:  streamlit run app.py
"""
import os

import joblib
import pandas as pd
import streamlit as st

from modern_checks import checks_level, modern_checks
from url_to_features import GROUPS, LABELS, url_to_features

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
CSV_PATH = os.path.join(HERE, "phishing.csv")

st.set_page_config(page_title="PHISHGUARD", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.verdict {border-radius: 14px; padding: 22px 26px; margin: 6px 0 18px 0; color: #fff;}
.verdict h2 {margin: 0; color: #fff; font-size: 1.9rem;}
.verdict p {margin: 4px 0 0 0; font-size: 1.05rem; opacity: .95;}
.v-danger {background: linear-gradient(135deg,#b91c1c,#ef4444);}
.v-warn   {background: linear-gradient(135deg,#c2410c,#f59e0b);}
.v-safe   {background: linear-gradient(135deg,#15803d,#22c55e);}
.sign {border-left: 4px solid #ef4444; background: rgba(239,68,68,.08);
       padding: 8px 12px; border-radius: 6px; margin-bottom: 6px;}
.sign.sus {border-left-color: #f59e0b; background: rgba(245,158,11,.10);}
.sign small {opacity: .75;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- model loading
@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    """Load model.joblib; if it is missing or made with another scikit-learn version,
    retrain from phishing.csv (same pipeline as the notebook)."""
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as e:
        if not os.path.exists(CSV_PATH):
            raise RuntimeError(f"Could not load model.joblib ({e}) and phishing.csv is missing.")
        from train_model import train
        bundle = train(CSV_PATH, verbose=False)
        try:
            joblib.dump(bundle, MODEL_PATH, compress=3)
        except Exception:
            pass
        return bundle, "Model was retrained from phishing.csv (saved model could not be loaded)."


@st.cache_data
def load_examples():
    if not os.path.exists(CSV_PATH):
        return None
    df = pd.read_csv(CSV_PATH).drop(columns=["Index"], errors="ignore").drop_duplicates()
    df["class"] = (df["class"] == -1).astype(int)
    return df


bundle, retrain_note = load_bundle()
COLUMNS = bundle["columns"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("PHISHGUARD")
    st.caption("Gradient Boosting phishing website detector")
    key = st.radio(
        "Model",
        ["E", "D"],
        format_func=lambda k: {"D": "D – Grid search best",
                               "E": "E – HTTPS-augmented (recommended)"}[k],
        help="E has the same settings as D but was also trained on phishing rows with HTTPS = 1. "
             "Most phishing sites today have a valid HTTPS certificate, so D tends to call them safe.")
    THRESHOLD = bundle["thresholds"][key]
    model = bundle["models"][key]["model"]
    m = bundle["metrics"][key]["normal"]
    st.markdown("**Test-set performance**")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['Accuracy']:.3f}")
    c2.metric("F1-score", f"{m['F1']:.3f}")
    c1.metric("Recall", f"{m['Recall']:.3f}")
    c2.metric("ROC-AUC", f"{m['AUC']:.3f}")
    st.divider()
    online = st.toggle("Online checks", value=True,
                       help="Check the SSL certificate, DNS, WHOIS and download the page. "
                            "Turn off to use only the URL text (faster, works offline).")
    use_extra = st.toggle("Extra modern checks", value=True,
                          help="Rule-based checks for tricks the 2010-2012 dataset does not cover: "
                               "brand names in fake domains, free hosting, abused domain endings, "
                               "look-alike letters and fake login forms. Reported separately from the model.")
    st.caption(f"Risk levels: Dangerous ≥ 80% · Suspicious ≥ {THRESHOLD:.0%} · Looks safe < {THRESHOLD:.0%}")
    st.divider()
    st.caption("CST 9/L – Machine Learning · University of Mindanao\n\n"
               "Aurelio, Daryl M. · Ilaga, Neilsen M.")
    if retrain_note:
        st.info(retrain_note)


# ---------------------------------------------------------------- helpers
LEVELS = {
    2: ("Dangerous", "v-danger", "This website shows strong signs of phishing. Do not enter any passwords or payment details."),
    1: ("Suspicious", "v-warn", "This website shows warning signs. Be careful and double-check the address."),
    0: ("Looks safe", "v-safe", "No strong signs of phishing were found."),
}


def model_level(risk):
    """2 = dangerous, 1 = suspicious, 0 = safe. The suspicious threshold was chosen with
    cross-validation on the training data so that about 97% of phishing sites are caught."""
    return 2 if risk >= 0.8 else (1 if risk >= THRESHOLD else 0)


def predict(features):
    row = pd.DataFrame([features])[COLUMNS]
    return float(model.predict_proba(row)[0, 1]), row


def show_result(risk, features, details=None, checks=None):
    lvl_model = model_level(risk)
    lvl_checks = {"high": 2, "medium": 1, None: 0}[checks_level(checks)] if checks else 0
    final = max(lvl_model, lvl_checks)
    title, css, msg = LEVELS[final]
    sub = f"Model phishing risk: {risk:.0%}"
    if checks:
        sub += f" · Extra checks: {len(checks)} red flag(s)"
    st.markdown(f'<div class="verdict {css}"><h2>{title}</h2><p>{sub}</p><p>{msg}</p></div>',
                unsafe_allow_html=True)
    st.progress(min(max(risk, 0.0), 1.0))
    if lvl_checks > lvl_model:
        st.caption(f"The model alone rated this site '{LEVELS[lvl_model][0]}'; the extra modern checks "
                   f"raised it to '{title}'.")

    if checks:
        st.subheader(f"Modern phishing red flags ({len(checks)})")
        st.caption("Rule-based checks for tricks the 2010–2012 dataset does not cover. "
                   "These are separate from the Gradient Boosting model.")
        for lvl, name, why in checks:
            css_c = "sign" if lvl == "high" else "sign sus"
            st.markdown(f'<div class="{css_c}"><b>{name}</b><br><small>{why}</small></div>',
                        unsafe_allow_html=True)
    if details:
        unknown = [k for k, v in details.items()
                   if any(w in v for w in ("Unknown", "not checked", "Not checked", "not downloaded",
                                           "could not be downloaded", "no longer exists"))]
        if len(unknown) > 5:
            st.warning(f"{len(unknown)} of 30 features could not be measured and were set to 0 "
                       "(unknown), so this result is less reliable. Turn on online checks or try "
                       "again if the page did not load.")

    imp = bundle["models"][key]["importance"]
    bad = sorted([k for k, v in features.items() if v == -1], key=lambda k: -imp.get(k, 0))
    sus = sorted([k for k, v in features.items() if v == 0 and k not in GROUPS["Not available today"]
                  and k != "WebsiteForwarding"], key=lambda k: -imp.get(k, 0))

    left, right = st.columns([1, 1])
    with left:
        st.subheader(f"Model warning signs ({len(bad)})")
        if not bad:
            st.success("No feature scored -1 (phishing).")
        for k in bad:
            why = f"<br><small>{details[k]}</small>" if details else ""
            st.markdown(f'<div class="sign"><b>{LABELS[k]}</b> <code>{k}</code>{why}</div>',
                        unsafe_allow_html=True)
    with right:
        st.subheader(f"Suspicious / unknown ({len(sus)})")
        if not sus:
            st.write("None.")
        for k in sus:
            why = f"<br><small>{details[k]}</small>" if details else ""
            st.markdown(f'<div class="sign sus"><b>{LABELS[k]}</b> <code>{k}</code>{why}</div>',
                        unsafe_allow_html=True)


def feature_table(features, details=None):
    sym = {1: "1 legitimate", 0: "0 suspicious", -1: "-1 phishing"}
    rows = []
    for group, cols in GROUPS.items():
        for k in cols:
            v = features[k]
            shown = (f"{v} (0/1 feature)" if k == "WebsiteForwarding" else sym[v])
            rows.append({"Group": group, "Feature": k, "Meaning": LABELS[k], "Value": shown,
                         **({"Reason": details[k]} if details else {})})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- main
st.title("PHISHGUARD")
st.markdown("Enter a website address. PHISHGUARD applies the 30 rules of the phishing websites "
            "dataset to it and the trained **Gradient Boosting** model estimates the phishing risk.")

tab_url, tab_manual, tab_model = st.tabs(["Check a URL", "Manual features", "About the model"])

# ---- Tab 1: URL check
with tab_url:
    with st.form("url_form"):
        url = st.text_input("Website URL", placeholder="e.g. https://www.google.com  or  "
                                                       "http://paypal-secure-login.xyz/verify")
        go = st.form_submit_button("Check website", type="primary", use_container_width=True)

    st.caption("Try: `https://www.bdo.com.ph` · `https://bdo-online-banking.web.app/` · "
               "`https://paypal-login-verify.com/signin` · `http://192.168.0.1/login.php`")

    if go and url.strip():
        with st.spinner("Extracting the 30 features" + (" (certificate, DNS, WHOIS, page)..." if online else "...")):
            feats, details, info = url_to_features(url, online=online)
            checks = (modern_checks(info["input_url"], info["final_url"], info["soup"])
                      if use_extra else None)
        risk, _ = predict(feats)
        st.markdown(f"**Checked:** `{info['input_url']}`")
        if info["redirected"]:
            st.markdown(f"**Redirected to:** `{info['final_url']}` (this is the site that was analysed)")
        show_result(risk, feats, details, checks)
        with st.expander("See all 30 features"):
            feature_table(feats, details)
    elif go:
        st.warning("Please enter a URL.")

# ---- Tab 2: manual features
with tab_manual:
    st.markdown("Set each of the 30 features yourself, or load a real website record from the "
                "dataset, to see how the model reacts.")
    examples = load_examples()
    if "manual" not in st.session_state:
        st.session_state.manual = {c: 1 for c in COLUMNS}
        st.session_state.manual["WebsiteForwarding"] = 0
        st.session_state.true_label = None

    b1, b2, b3 = st.columns(3)
    if examples is not None:
        if b1.button("Random phishing record", use_container_width=True):
            r = examples[examples["class"] == 1].sample(1).iloc[0]
            st.session_state.manual = {c: int(r[c]) for c in COLUMNS}
            st.session_state.true_label = "phishing"
        if b2.button("Random legitimate record", use_container_width=True):
            r = examples[examples["class"] == 0].sample(1).iloc[0]
            st.session_state.manual = {c: int(r[c]) for c in COLUMNS}
            st.session_state.true_label = "legitimate"
    if b3.button("Reset all to legitimate (1)", use_container_width=True):
        st.session_state.manual = {c: 1 for c in COLUMNS}
        st.session_state.manual["WebsiteForwarding"] = 0
        st.session_state.true_label = None
    for c in COLUMNS:                      # push values into the widgets
        st.session_state[f"f_{c}"] = st.session_state.manual[c]

    opts3 = [1, 0, -1]
    fmt = {1: "1 · legitimate", 0: "0 · suspicious", -1: "-1 · phishing"}
    values = {}
    for group, cols in GROUPS.items():
        st.markdown(f"**{group}**")
        grid = st.columns(4)
        for i, c in enumerate(cols):
            with grid[i % 4]:
                if c == "WebsiteForwarding":
                    values[c] = st.selectbox(LABELS[c], [0, 1], key=f"f_{c}",
                                             format_func=lambda v: f"{v} · {'≤1 redirect' if v == 0 else '2+ redirects'}")
                else:
                    values[c] = st.selectbox(LABELS[c], opts3, key=f"f_{c}", format_func=fmt.get,
                                             help=c)
    st.session_state.manual = values

    risk, _ = predict(values)
    st.divider()
    if st.session_state.true_label:
        st.info(f"Loaded record's real label: **{st.session_state.true_label}**")
    show_result(risk, values)

# ---- Tab 3: model info
with tab_model:
    info = bundle["info"]
    st.subheader("Data")
    a, b, c, d = st.columns(4)
    a.metric("Original records", f"{info['rows_raw']:,}")
    b.metric("After removing duplicates", f"{info['rows_clean']:,}")
    c.metric("Training records", f"{info['train']:,}")
    d.metric("Testing records", f"{info['test']:,}")

    p = bundle["params"]
    st.subheader("Model")
    st.markdown(f"Gradient Boosting Classifier · **{p['n_estimators']} trees**, learning rate "
                f"**{p['learning_rate']}**, max depth **{p['max_depth']}** (best of 16 grid-search "
                "combinations, 5-fold cross-validation on training data only).")

    st.subheader("Test results (real test data only)")
    rows = []
    for k, label in [("D", "D – Grid search best"), ("E", "E – HTTPS-augmented")]:
        for t, tl in [("normal", "Normal test set"), ("stress", "Stress test: all phishing have HTTPS = 1")]:
            r = bundle["metrics"][k][t]
            rows.append({"Model": label, "Test": tl, **{x: round(r[x], 3) for x in
                         ["Accuracy", "Precision", "Recall", "F1", "AUC"]},
                         "Missed phishing": r["FN"], "False alarms": r["FP"]})
    for k, label in [("D", "D – Grid search best"), ("E", "E – HTTPS-augmented")]:
        r = bundle["metrics"][k]["threshold"]
        rows.append({"Model": label, "Test": f"Normal test set, threshold {r['Threshold']:.2f}",
                     "Accuracy": round(r["Accuracy"], 3), "Precision": round(r["Precision"], 3),
                     "Recall": round(r["Recall"], 3), "F1": None, "AUC": None,
                     "Missed phishing": r["FN"], "False alarms": r["FP"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("The app's 'Suspicious' level starts at a lower threshold than 0.5. It was chosen with "
               "5-fold cross-validation on the training data only, as the highest threshold that still "
               "catches at least 97% of phishing sites (the documentation's first recommendation).")
    st.caption("The stress test sets HTTPS = 1 on every phishing site in the test set, because most "
               "phishing sites use HTTPS today (APWG: about 84% in Q4 2020), while the dataset is from 2010–2012.")

    left, right = st.columns(2)
    with left:
        st.subheader(f"Confusion matrix – model {key}")
        r = bundle["metrics"][key]["normal"]
        cm = pd.DataFrame([[r["TN"], r["FP"]], [r["FN"], r["TP"]]],
                          index=["Actual legitimate", "Actual phishing"],
                          columns=["Predicted legitimate", "Predicted phishing"])
        st.dataframe(cm, use_container_width=True)
    with right:
        st.subheader(f"Top 10 features – model {key}")
        import altair as alt
        imp = (pd.Series(bundle["models"][key]["importance"]).sort_values(ascending=False)
               .head(10).rename_axis("Feature").reset_index(name="Importance"))
        st.altair_chart(alt.Chart(imp).mark_bar(color="#b91c1c").encode(
            x=alt.X("Importance:Q"), y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")]).properties(height=300),
            use_container_width=True)

    st.subheader("Limitations")
    st.markdown("""
- Five features (**WebsiteTraffic, PageRank, GoogleIndex, LinksPointingToPage, StatsReport**) depend on
  services that no longer exist, so the app sets them to 0 (unknown).
- Some rules are simplified compared with the dataset authors' original definitions.
- The model was trained on 2010–2012 data, so it cannot see modern tricks such as brand names in
  fake domains or phishing pages on free hosting. The app adds separate rule-based **extra modern
  checks** for these, shown apart from the model's prediction.
- This app is an **academic prototype**, not a replacement for browser protection such as Google
  Safe Browsing.
""")
