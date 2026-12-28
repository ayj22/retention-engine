"""Streamlit app: `make app`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent import board, chat, core, decision, look, ui  # noqa: E402
from agent.common import DataError  # noqa: E402
from agent.notes import NOTES, PROBLEM, tip  # noqa: E402

st.set_page_config(page_title=core.NAME, page_icon="🎯", layout="wide")
ui.load_env()
look.hero("Customer Retention Engine", "Decide who hears from you this week, and who is better left alone.", PROBLEM)
scout = st.container()
frame = ui.data(st.cache_data(core.generate))
cap = st.sidebar.slider("Most customers to contact", 0, 100, 40, step=5, format="%d%%", help=tip("Most customers to contact")) / 100
try:
    result = st.cache_data(core.run)(frame, cap)
except (DataError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

COLORS = alt.Scale(domain=list(core.ACTIONS), range=["#e4dfdc", "#8fa8cc", "#ff7a4d"])
table, people = result["table"].set_index("policy"), result["customers"]
lift = table.loc["Model's next best action", "margin_per_customer"] - table.loc["Contact nobody", "margin_per_customer"]
counts = people["action"].value_counts()
figures = {"Reminders to send": f"{counts.get('reminder', 0):,}", "Discounts to send": f"{counts.get('discount', 0):,}",
           "Left alone": f"{counts.get('none', 0):,}", "Extra margin per customer": f"${lift:.2f}"}
for column, (label, value) in zip(st.columns(4), figures.items()):
    column.container(border=True).metric(label, value, help=tip(label))

decide_tab, explore_tab = st.tabs(["Decide", "Explore the data"])
with decide_tab:
    solved = board.board(decision.build(result, cap))

with explore_tab:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Who gets what", help=tip("Who gets what"))
        grid = people.assign(
            recency=pd.cut(people["weeks_since_order"], [-1, 3, 11, 23, 35, 10_000],
                           labels=["0-3", "4-11", "12-23", "24-35", "36+"]).astype(str),
            engagement=pd.cut(people["email_engagement"], [-0.01, 0.2, 0.4, 0.6, 1],
                              labels=["low", "fair", "good", "high"]).astype(str))
        cells = grid.groupby(["recency", "engagement"])["action"].agg(
            main=lambda a: a.mode().iat[0], customers="size", share=lambda a: a.value_counts(normalize=True).iat[0])
        cells = cells.reset_index()
        base = alt.Chart(cells).encode(
            x=alt.X("recency:N", sort=["0-3", "4-11", "12-23", "24-35", "36+"], title="Weeks since last order", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("engagement:N", sort=["high", "good", "fair", "low"], title="Email engagement"),
            tooltip=["recency", "engagement", "customers", "main", alt.Tooltip("share:Q", format=".0%")])
        st.altair_chart((base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("main:N", scale=COLORS, title="Most common action"))
            + base.mark_text(color="#140e0c").encode(text="main:N")).properties(height=300), width="stretch")
    with right:
        st.subheader("Against simpler rules", help=tip("Against simpler rules"))
        bars = alt.Chart(result["table"]).encode(y=alt.Y("policy:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                                                 x=alt.X("margin_per_customer:Q", title="Margin per customer ($)",
                                                         scale=alt.Scale(domain=[0, result["table"]["margin_per_customer"].max() * 1.2])))
        st.altair_chart((bars.mark_bar(cornerRadiusEnd=4, color="#d93a10")
                         + bars.mark_text(align="left", dx=4).encode(text=alt.Text("margin_per_customer:Q", format="$.2f"))
                         ).properties(height=180), width="stretch")
        st.caption("Measured on customers the model did not learn from. The sample is noisy; see the scorecard.")

    st.subheader("Look up a customer", help=tip("Look up a customer"))
    chosen = st.selectbox("Customer", people["customer_id"].head(500), help="The first 500 planned customers.")
    one = people[people["customer_id"] == chosen].iloc[0]
    st.write(ui.md(f"Last order {int(one['weeks_since_order'])} weeks ago, {int(one['orders_12m'])} orders in a year, "
                   f"usual order ${one['avg_order']:.0f}. Decision: {one['action']}."))
    for column, action in zip(st.columns(3), core.ACTIONS):
        column.metric(f"Expected margin: {action}", f"${one['value_' + action]:.2f}", help=tip("Expected margin"))

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Brief", help=tip("Brief"))
        ui.brief(result)
    with right:
        st.subheader("Contact list", help=tip("Contact list"))
        st.caption("The planned action for every customer, for your email tool.")
        st.download_button("Download the contact list", ui.csv(result["actions"]), "contact_list.csv")

with scout:
    chat.render(solved, NOTES, figures, PROBLEM, result["facts"], ui.connect())
