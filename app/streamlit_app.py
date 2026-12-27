"""Explore the trade-off behind a heart check invitation rule: who is invited, found and missed."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
SOURCE = "https://zenodo.org/records/15364962"
CDC = "https://www.cdc.gov/BRFSS/annual_data/annual_2020.html"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8983"

st.set_page_config(page_title="Who gets a heart check?", page_icon="🫀", layout="centered")


@st.cache_data
def load():
    return pd.read_csv(DATA / "model_cutoffs.csv"), pd.read_csv(DATA / "age_sex_cutoffs.csv")


def share_interval(found, total, z=1.96):
    """95% Wilson interval for a share."""
    share = found / total
    middle = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return middle - half, middle + half


model, simple = load()
everyone = model[model["view"] == "Everyone"].sort_values("cutoff")

st.title("Who gets a heart check?")
st.write(
    "A clinic cannot invite everyone. This app shows what happens when it invites people whose survey answers "
    "suggest a higher chance of heart disease. Move the cut-off to see who is invited, who is found and who is missed."
)
st.info(
    "This shows how one invitation rule works across a group of people. It cannot tell you about your own health. "
    "The model recognises people who already report heart disease, and does not predict who will develop it."
)

percent = st.slider("Invite people whose estimated chance is at least", 1.0, 40.0, 10.0, 0.5, format="%.1f%%")
at_cutoff = model[np.isclose(model["cutoff"], percent / 100)]
total = at_cutoff[at_cutoff["view"] == "Everyone"].iloc[0]

per_1000 = 1000 / total.people
# Rounded first, so that the numbers on screen add up
invited, found, cases = (round(n * per_1000) for n in (total.invited, total.found, total.cases))
found_share = total.found / total.cases

st.subheader("For every 1,000 people")
columns = st.columns(4)
for column, label, value, note in zip(
    columns,
    ["Invited", "Cases found", "Cases missed", "Invited, no heart disease"],
    [invited, found, cases - found, invited - found],
    ["of 1,000 people", f"of {cases} who report heart disease", f"{1 - found_share:.0%} of cases", "invited but not a case"],
):
    column.metric(label, value)
    column.caption(note)

# Age and sex rule at the same share of cases found
curve = simple.sort_values("found")
simple_invited = np.interp(total.found, curve["found"], curve["invited"]) * per_1000
st.write(
    f"Choosing by **age and sex alone** would take about **{simple_invited:.0f}** invitations "
    f"to find the same number of cases, against **{invited}** with the model."
)

figure = go.Figure()
for frame, name, color in [(curve, "Age and sex only", GREY), (everyone, "Model with 17 answers", BLUE)]:
    figure.add_scatter(
        x=frame["invited"] * per_1000, y=frame["found"] / frame["cases"] * 100, mode="lines", name=name,
        line=dict(color=color, width=2.5),
        hovertemplate="Invite %{x:.0f} per 1,000: find %{y:.0f}% of cases<extra>" + name + "</extra>",
    )
figure.add_scatter(
    x=[total.invited * per_1000], y=[found_share * 100], mode="markers", name="Your cut-off",
    marker=dict(color=ORANGE, size=13),
    hovertemplate="Invite %{x:.0f} per 1,000: find %{y:.0f}% of cases<extra>Your cut-off</extra>",
)
figure.update_layout(
    height=360, margin=dict(l=0, r=0, t=10, b=0), hovermode="closest",
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
    xaxis=dict(title="Invitations per 1,000 people", range=[0, 1000]),
    yaxis=dict(title="Cases found (%)", range=[0, 102]),
)
st.plotly_chart(figure)

st.subheader("Who is missed?")
view = st.radio("Compare by", ["Sex", "Age group", "Race"], horizontal=True)
groups = at_cutoff[at_cutoff["view"] == view].copy()
groups["share"] = groups["found"] / groups["cases"] * 100
low, high = share_interval(groups["found"], groups["cases"])
groups["low"], groups["high"] = low * 100, high * 100
groups = groups.sort_values("group", ascending=False)

chart = go.Figure()
chart.add_scatter(
    x=groups["share"], y=groups["group"], mode="markers", marker=dict(color=BLUE, size=11),
    error_x=dict(type="data", symmetric=False, array=groups["high"] - groups["share"],
                 arrayminus=groups["share"] - groups["low"], color=BLUE, thickness=2, width=5),
    customdata=groups[["low", "high", "cases"]],
    hovertemplate="%{y}: %{x:.0f}% found (%{customdata[0]:.0f}% to %{customdata[1]:.0f}%), "
                  "%{customdata[2]} cases<extra></extra>",
)
chart.add_vline(x=found_share * 100, line=dict(color=GREY, dash="dot"))
chart.update_layout(
    height=110 + 36 * len(groups), margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
    xaxis=dict(title="Cases found (%)", range=[-2, 102]), yaxis=dict(type="category"),
)
st.plotly_chart(chart)
st.caption(
    "Bars are 95% intervals, which are wide where a group has few cases. The dotted line is the share found overall. "
    "One cut-off for everyone finds fewer cases in groups where heart disease is less common."
)

with st.expander("See the groups as a table"):
    st.dataframe(
        pd.DataFrame({
            view: groups["group"], "People": groups["people"], "Cases": groups["cases"],
            "Invited (%)": (groups["invited"] / groups["people"] * 100).round(1),
            "Cases found (%)": groups["share"].round(1),
            "Cases missed": groups["cases"] - groups["found"],
        }).iloc[::-1],
        hide_index=True,
    )

with st.expander("How does this work?"):
    st.write(
        f"A logistic regression model was trained on 255,836 adults from a 2020 US health survey. The numbers here come "
        f"from {total.people:,} other adults it had not seen. The project's notebook aims to find about 75% of cases, "
        "which gives a cut-off of about 10%, the starting point here."
    )
    st.write(
        "The survey answers are self-reported, and the results are not weighted to match the US population. "
        "The model has not been tested in any other country or year."
    )

st.divider()
st.caption(
    f"Data: Kumar and Pande, [BRFSS 2020 Heart Disease Dataset (Cleaned Version)]({SOURCE}), CC BY 4.0, from the CDC's "
    f"[2020 Behavioral Risk Factor Surveillance System]({CDC}). The app stores group totals only, not individual answers. "
    "This is an independent project, not a CDC product or a medical tool."
)
