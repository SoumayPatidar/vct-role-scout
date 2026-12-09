# VCT Role Scout: Streamlit client
# DATS 6401 Final Project - Soumay Patidar
#
# The Scout tab sends a player's stats to the FastAPI server (server/server.py) and shows
# the role the stats look like, how sure the model is, and the most similar pros.
# The other tabs explore the data.
#
# Data: Kaggle "Valorant Champion Tour 2021-2023 Data" by ryanluong1 (covers 2021-2026),
#       combined into 3 files with combine_vct.py
# Images: valorant-api.com (fan API for official Valorant art)
#
# run from the client folder with: streamlit run app.py   (start the server first)

import os
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import requests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="VCT Role Scout", layout="wide")

# where the FastAPI server runs (set API_URL when the server is deployed somewhere else)
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
DATA = Path(__file__).resolve().parent.parent / "data"
SERVER_DOWN = (f"Could not reach the model server at {API_URL}. If you run it yourself, start it with "
               "`uvicorn server:app` in the server folder. On the public version the free server sleeps after "
               "15 minutes without visitors: wait a minute and refresh the page.")

RED = "#FF4655"
DARK = "#0F1923"
CARD = "#1B2733"
WHITE = "#ECE8E1"
GREY = "#8B97A2"
TEAL = "#2EC4B6"

ROLE_COLORS = {"Duelist": "#FF4655", "Initiator": "#F2C14E",
               "Controller": "#9B7BFF", "Sentinel": "#2EC4B6"}

# Agent roles (checked against valorant-api.com)
ROLES = {
    "jett": "Duelist", "phoenix": "Duelist", "raze": "Duelist", "reyna": "Duelist", "yoru": "Duelist",
    "neon": "Duelist", "iso": "Duelist", "waylay": "Duelist", "hush": "Duelist",
    "sova": "Initiator", "breach": "Initiator", "skye": "Initiator", "kayo": "Initiator",
    "fade": "Initiator", "gekko": "Initiator", "tejo": "Initiator",
    "brimstone": "Controller", "viper": "Controller", "omen": "Controller", "astra": "Controller",
    "harbor": "Controller", "clove": "Controller", "miks": "Controller",
    "sage": "Sentinel", "cypher": "Sentinel", "killjoy": "Sentinel", "chamber": "Sentinel",
    "deadlock": "Sentinel", "vyse": "Sentinel", "veto": "Sentinel",
}

# The 18 international events with their host city (added by hand, not in the dataset).
# order = when the event happened inside that year
EVENTS = pd.DataFrame([
    ["Valorant Champions Tour Stage 2: Masters Reykjavík", "Masters Reykjavík 2021", 1, "Reykjavík", 64.15, -21.94],
    ["Valorant Champions Tour Stage 3: Masters Berlin", "Masters Berlin 2021", 2, "Berlin", 52.52, 13.40],
    ["Valorant Champions 2021", "Champions 2021", 3, "Berlin", 52.52, 13.40],
    ["Valorant Champions Tour Stage 1: Masters Reykjavík", "Masters Reykjavík 2022", 1, "Reykjavík", 64.15, -21.94],
    ["Valorant Champions Tour Stage 2: Masters Copenhagen", "Masters Copenhagen 2022", 2, "Copenhagen", 55.68, 12.57],
    ["Valorant Champions 2022", "Champions 2022", 3, "Istanbul", 41.01, 28.98],
    ["Champions Tour 2023: Lock-In Sao Paulo", "Lock-In São Paulo 2023", 1, "São Paulo", -23.55, -46.63],
    ["Champions Tour 2023: Masters Tokyo", "Masters Tokyo 2023", 2, "Tokyo", 35.68, 139.65],
    ["Valorant Champions 2023", "Champions 2023", 3, "Los Angeles", 34.05, -118.24],
    ["Champions Tour 2024: Masters Madrid", "Masters Madrid 2024", 1, "Madrid", 40.42, -3.70],
    ["Champions Tour 2024: Masters Shanghai", "Masters Shanghai 2024", 2, "Shanghai", 31.23, 121.47],
    ["Valorant Champions 2024", "Champions 2024", 3, "Seoul", 37.57, 126.98],
    ["Valorant Masters Bangkok 2025", "Masters Bangkok 2025", 1, "Bangkok", 13.76, 100.50],
    ["Valorant Masters Toronto 2025", "Masters Toronto 2025", 2, "Toronto", 43.65, -79.38],
    ["Valorant Champions 2025", "Champions 2025", 3, "Paris", 48.86, 2.35],
    ["Valorant Masters Santiago 2026", "Masters Santiago 2026", 1, "Santiago", -33.45, -70.67],
    ["Valorant Masters London 2026", "Masters London 2026", 2, "London", 51.51, -0.13],
    ["Valorant Champions 2026", "Champions 2026", 3, "Shanghai", 31.23, 121.47],
], columns=["Tournament", "Event", "order", "City", "lat", "lon"])


# data

@st.cache_data
def load_data():
    agents = pd.read_csv(DATA / "agents_all.csv")
    maps = pd.read_csv(DATA / "maps_all.csv")
    players = pd.read_csv(DATA / "players_all.csv")

    # this dashboard only uses the international events (2 Masters + Champions every year)
    # so every year is compared on the same level
    agents = agents[agents["International"]].merge(EVENTS[["Tournament", "Event", "order"]], on="Tournament")
    maps = maps[maps["International"]].merge(EVENTS[["Tournament", "Event", "order"]], on="Tournament")
    players = players[players["International"]].merge(EVENTS[["Tournament", "Event", "order"]], on="Tournament")

    agents["Role"] = agents["Agent"].map(ROLES)
    return agents, maps, players


@st.cache_data
def load_scout_data():
    # every player and event (regional ones too) with 100+ rounds, the same rows the model learned from
    p = pd.read_csv(DATA / "players_all.csv").dropna(subset=["Player", "Main Role"])
    p = p[p["Rounds Played"] >= 100].copy()
    p["First Kills Per Round"] = p["First Kills"] / p["Rounds Played"]
    p["First Deaths Per Round"] = p["First Deaths"] / p["Rounds Played"]
    return p.dropna(subset=["Average Combat Score", "Kills:Deaths", "KAST %", "Average Damage Per Round",
                            "Kills Per Round", "Assists Per Round", "Headshot %"])


@st.cache_data(ttl=86400)
def load_images():
    agent_img = {}
    map_img = {}
    role_img = {}
    try:
        r = requests.get("https://valorant-api.com/v1/agents?isPlayableCharacter=true", timeout=10)
        for a in r.json()["data"]:
            name = a["displayName"].lower().replace("/", "")  # KAY/O -> kayo
            agent_img[name] = {"icon": a["displayIcon"], "portrait": a["fullPortrait"]}
            role_img[a["role"]["displayName"]] = a["role"]["displayIcon"]
        r = requests.get("https://valorant-api.com/v1/maps", timeout=10)
        for m in r.json()["data"]:
            if m["splash"]:
                map_img[m["displayName"]] = m["splash"]
    except Exception:
        pass  # if the API is down the charts still work, just without pictures
    return agent_img, map_img, role_img


@st.cache_data(ttl=300)
def get_model_info():
        # only a good answer is cached; if the server is down this raises, so the next visit tries again
    r = requests.get(f"{API_URL}/model-info", timeout=90)
    r.raise_for_status()
    return r.json()


agents, maps, players = load_data()
scout_data = load_scout_data()
agent_img, map_img, role_img = load_images()

overall = agents[agents["Map"] == "All Maps"]       # one row per agent per event
per_map = agents[agents["Map"] != "All Maps"]       # one row per agent per map per event
maps_total = maps[maps["Map"] == "All Maps"]
maps_each = maps[maps["Map"] != "All Maps"]
YEARS = sorted(agents["year"].unique())


def nice(agent):
    if agent == "kayo":
        return "KAY/O"
    return agent.title()


def style(fig, height=400):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(color=WHITE))
    return fig


def tile(label, value, sub=""):
    st.markdown(f"""<div class="tile"><div class="label">{label}</div>
                <div class="value">{value}</div><div class="sub">{sub}</div></div>""",
                unsafe_allow_html=True)


def agent_picture(agent, kind="icon", width=80):
    if agent in agent_img:
        st.image(agent_img[agent][kind], width=width)


def player_summary(df):
    # one row per player, stats weighted by rounds played across the selected events
    def wavg(g, col):
        g = g.dropna(subset=[col])
        if g["Rounds Played"].sum() == 0:
            return np.nan
        return (g[col] * g["Rounds Played"]).sum() / g["Rounds Played"].sum()

    rows = []
    for name, g in df.groupby("Player"):
        g = g.sort_values(["year", "order"])
        rounds = g["Rounds Played"].sum()
        rows.append({
            "Player": name,
            "Team": g["Teams"].iloc[-1],
            "Events": len(g),
            "Rounds": rounds,
            "Rating": wavg(g, "Rating"),
            "ACS": wavg(g, "Average Combat Score"),
            "K/D": g["Kills"].sum() / max(g["Deaths"].sum(), 1),
            "ADR": wavg(g, "Average Damage Per Round"),
            "KAST %": wavg(g, "KAST %"),
            "HS %": wavg(g, "Headshot %"),
            "Kills/Round": g["Kills"].sum() / rounds,
            "Assists/Round": g["Assists"].sum() / rounds,
            "First Kills/Round": g["First Kills"].sum() / rounds,
            "First Deaths/Round": g["First Deaths"].sum() / rounds,
            "Main Role": g["Main Role"].mode()[0] if g["Main Role"].notna().any() else "Unknown",
        })
    return pd.DataFrame(rows)


#  style

banner = map_img.get("Ascent", "")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&display=swap');
.stApp {{
    background:
        repeating-linear-gradient(135deg, rgba(255,70,85,0.03) 0px, rgba(255,70,85,0.03) 2px, transparent 2px, transparent 28px),
        radial-gradient(circle at 100% 0%, #3a1d26 0%, #0F1923 40%);
}}
h1, h2, h3 {{ font-family: 'Bebas Neue', sans-serif !important; letter-spacing: 1px; font-weight: 400 !important; }}
.banner {{
    background-image: linear-gradient(90deg, #0F1923 25%, rgba(15,25,35,0.35)), url('{banner}');
    background-size: cover; background-position: center;
    padding: 40px 30px; border-bottom: 3px solid #FF4655; margin-bottom: 10px;
    clip-path: polygon(0 0, 100% 0, 100% 85%, 97% 100%, 0 100%);
}}
.banner h1 {{ font-size: 64px; margin: 0; color: #ECE8E1; }}
.banner p {{ color: #c9c4bc; margin: 0; font-size: 17px; }}
.tile {{
    background: #1B2733; border: 1px solid #2c3a47; border-left: 4px solid #FF4655;
    padding: 12px 16px; margin-bottom: 12px; min-height: 110px;
    clip-path: polygon(0 0, 100% 0, 100% 80%, 94% 100%, 0 100%);
}}
.tile .label {{ font-size: 12px; color: #8B97A2; text-transform: uppercase; letter-spacing: 1px; }}
.tile .value {{ font-family: 'Bebas Neue', sans-serif; font-size: 42px; color: #ECE8E1; line-height: 1.1; }}
.tile .sub {{ font-size: 13px; color: #FF4655; }}
.stTabs [data-baseweb="tab"] {{ font-family: 'Bebas Neue', sans-serif; font-size: 24px; letter-spacing: 1px; }}
</style>
<div class="banner">
    <h1>VCT Role Scout</h1>
    <p>Duelist, Sentinel or Utility? What a player's stats say about how they play. Built on six years of pro Valorant, 2021 - 2026</p>
</div>
""", unsafe_allow_html=True)

tab_scout, tab_model, tab0, tab1, tab2, tab3 = st.tabs(
    ["Scout", "How sure is it", "Overview", "Agents", "Maps", "Players"])

# the 9 stats the model uses: (name the server expects, column in the data, short label)
STATS = [("acs", "Average Combat Score", "ACS"), ("kd", "Kills:Deaths", "K/D"), ("kast", "KAST %", "KAST %"),
         ("adr", "Average Damage Per Round", "ADR"), ("kpr", "Kills Per Round", "Kills/Round"),
         ("apr", "Assists Per Round", "Assists/Round"), ("fkpr", "First Kills Per Round", "First Kills/Round"),
         ("fdpr", "First Deaths Per Round", "First Deaths/Round"), ("hs", "Headshot %", "HS %")]
STAT_COLS = [col for _, col, _ in STATS]
STAT_LABELS = [label for _, _, label in STATS]
ROLE_ORDER = ["Duelist", "Initiator", "Controller", "Sentinel"]

# the model works with 3 groups: Initiators and Controllers are one "Utility" group
GROUP_ORDER = ["Duelist", "Sentinel", "Utility"]
GROUP_COLORS = {"Duelist": RED, "Sentinel": TEAL, "Utility": "#9B7BFF"}
GROUP_OF = {"Duelist": "Duelist", "Sentinel": "Sentinel", "Initiator": "Utility", "Controller": "Utility"}
GROUP_TEXT = {"Duelist": "entry fragger", "Sentinel": "anchor / site holder", "Utility": "Initiator or Controller"}


@st.cache_data(ttl=600)
def ask_server(values):
        # sends the stats to the FastAPI server; only a good answer is cached, errors are raised
    r = requests.post(f"{API_URL}/predict", json=dict(values), timeout=90)
    if r.status_code != 200:
        raise ValueError(f"The server did not accept these numbers (status {r.status_code}): {r.text[:300]}")
    return r.json()


@st.cache_data
def role_map_pca(df):
    # PCA of every player-event, used to show where a scouted player sits
    scaler = StandardScaler().fit(df[STAT_COLS])
    pca = PCA(n_components=2).fit(scaler.transform(df[STAT_COLS]))
    xy = pca.transform(scaler.transform(df[STAT_COLS]))
    out = df[["Player", "Teams", "Tournament", "Main Role"]].copy()
    out["PC1"], out["PC2"] = xy[:, 0], xy[:, 1]
    return out, scaler, pca


def group_icons(group, width):
    # Utility has no icon of its own, so show the Initiator and Controller icons
    names = ["Initiator", "Controller"] if group == "Utility" else [group]
    cols = st.columns(len(names))
    for col, name in zip(cols, names):
        if name in role_img:
            col.image(role_img[name], width=width)


# SCOUT TAB
with tab_scout:
    st.markdown("## Scout a player")
    st.caption("Pick any player from a VCT event (regional leagues included), or type the 9 stats from a vlr.gg "
               "player page. The stats go to the model server, which says what kind of player they look like: "
               "a Duelist (entry fragger), a Sentinel (anchor) or a Utility player (Initiator or Controller).")

    source = st.radio("Where do the stats come from?", ["A player in the dataset", "I'll type them in"], horizontal=True)
    actual = None
    if source == "A player in the dataset":
        c1, c2, c3 = st.columns([1, 2, 2])
        s_year = c1.selectbox("Season", sorted(scout_data["year"].unique(), reverse=True), key="s_year")
        in_year = scout_data[scout_data["year"] == s_year]
        s_event = c2.selectbox("Event", sorted(in_year["Tournament"].unique()))
        in_event = in_year[in_year["Tournament"] == s_event].sort_values("Player").reset_index(drop=True)
        player_labels = (in_event["Player"] + " (" + in_event["Teams"] + ")").tolist()
        s_player = c3.selectbox("Player", player_labels)
        row = in_event.loc[player_labels.index(s_player)]
        values = {key: round(float(row[col]), 3) for key, col, _ in STATS}
        group_share = {"Duelist": row["Duelist %"], "Sentinel": row["Sentinel %"],
                       "Utility": row["Initiator %"] + row["Controller %"]}
        actual = {"role": row["Main Role"], "group": max(group_share, key=group_share.get),
                  "share": max(group_share.values()), "rounds": int(row["Rounds Played"])}
        st.dataframe(pd.DataFrame([values]).rename(columns=dict(zip([k for k, _, _ in STATS], STAT_LABELS))),
                     hide_index=True, width="stretch")
        request = tuple(values.items()) + (("exclude", row["Player"]),)
    else:
        med = scout_data[STAT_COLS].median()
        steps = {"acs": 1.0, "kd": 0.01, "kast": 1.0, "adr": 1.0, "kpr": 0.01, "apr": 0.01,
                 "fkpr": 0.01, "fdpr": 0.01, "hs": 1.0}
        values = {}
        cols = st.columns(3)
        for i, (key, col, label) in enumerate(STATS):
            values[key] = cols[i % 3].number_input(label, min_value=0.0, value=round(float(med[col]), 2),
                                                   step=steps[key], key="in_" + key)
        request = tuple(values.items())

    try:
        with st.spinner("Asking the model server..."):
            answer, error = ask_server(request), None
    except requests.exceptions.RequestException:
        answer, error = None, SERVER_DOWN
    except ValueError as e:
        answer, error = None, str(e)

    if error:
        st.error(error)
    else:
        probs = answer["probabilities"]
        pred = answer["predicted_group"]
        st.markdown("---")
        c1, c2 = st.columns([1, 1.4])
        with c1:
            a, b = st.columns([1, 2.5])
            with a:
                group_icons(pred, 60)
            with b:
                st.markdown(f"<div style='font-size:13px;color:{GREY}'>STATS LOOK LIKE A</div>"
                            f"<div style='font-family:Bebas Neue,sans-serif;font-size:54px;line-height:1'>{pred.upper()}</div>"
                            f"<div style='font-size:14px;color:{GREY}'>{GROUP_TEXT[pred]}</div>",
                            unsafe_allow_html=True)
            conf = answer["confidence"]
            if conf == "Unclear":
                st.markdown(f"**Confidence: Unclear.** The stats fit {pred} and {answer['second_choice']} "
                            f"about equally, so treat this as a coin flip between the two.")
            else:
                st.markdown(f"**Confidence: {conf}.** Second choice: {answer['second_choice']}.")
            st.markdown(f"In testing on 2025-2026 games, when the model was this sure it was right "
                        f"**{answer['test_accuracy_at_this_confidence'] * 100:.0f}%** of the time.")

            if actual is not None:
                plays = f"plays {actual['role']}"
                if actual["share"] < 70:
                    tile("Role fit", "Flex player", f"no group over 70% of {actual['rounds']} rounds, "
                                                    "so mixed results are expected")
                elif actual["group"] == pred:
                    tile("Role fit", "Match", f"{plays} ({actual['share']:.0f}% of {actual['rounds']} rounds "
                                              f"as {actual['group']}) and the stats agree")
                else:
                    tile("Role fit", "Mismatch", f"{plays} ({actual['share']:.0f}% of {actual['rounds']} rounds "
                                                 f"as {actual['group']}) but the stats look like a {pred}")
            for w in answer["warnings"]:
                st.warning(w)
        with c2:
            pr = pd.DataFrame({"Group": GROUP_ORDER, "Probability": [probs[g] * 100 for g in GROUP_ORDER]})
            fig = px.bar(pr, x="Probability", y="Group", orientation="h", color="Group",
                         color_discrete_map=GROUP_COLORS, text=pr["Probability"].round(0).astype(int).astype(str) + "%")
            fig.update_layout(title="Probability of each group", showlegend=False, xaxis_range=[0, 100],
                              xaxis_title="%", yaxis_title="")
            fig.update_yaxes(categoryorder="array", categoryarray=GROUP_ORDER[::-1])
            st.plotly_chart(style(fig, 300), width="stretch")

        #  similar pros
        st.markdown("## Pros with the most similar stats")
        st.caption("Closest players from the international events (one row per player and season), "
                   "after putting all 9 stats on the same scale. Lower distance = more similar.")
        sims = answer["similar_pros"]
        cols = st.columns(len(sims))
        for col, s in zip(cols, sims):
            with col:
                if s["role"] in role_img:
                    st.image(role_img[s["role"]], width=40)
                st.markdown(f"**{s['player']}**  \n{s['team']} {s['year']}  \n{s['role']} · distance {s['distance']}")

        pro_names = [f"{s['player']} ({s['team']} {s['year']})" for s in sims]
        pick = st.selectbox("Compare with", pro_names)
        pro = sims[pro_names.index(pick)]
        # percentile of each stat among all player-events in the data
        me_pct = [(scout_data[col] < values[key]).mean() * 100 for key, col, _ in STATS]
        pro_pct = [(scout_data[col] < pro["stats"][col]).mean() * 100 for _, col, _ in STATS]
        fig = go.Figure()
        for name, vals, color in [("This player", me_pct, RED), (pro["player"], pro_pct, TEAL)]:
            fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=STAT_LABELS + [STAT_LABELS[0]], fill="toself",
                                          name=name, line=dict(color=color, width=2), opacity=0.7))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(range=[0, 100], gridcolor="#2c3a47", tickvals=[25, 50, 75],
                                                     tickfont_size=9),
                                     angularaxis=dict(gridcolor="#2c3a47")),
                          legend=dict(orientation="h", y=-0.1),
                          title="Percentile of each stat among all player-events (100+ rounds)")
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.plotly_chart(style(fig, 460), width="stretch")
        with c2:
            table = pd.DataFrame({"Stat": STAT_LABELS, "This player": [round(values[k], 2) for k, _, _ in STATS],
                                  pro["player"]: [round(pro["stats"][c], 2) for c in STAT_COLS]})
            st.dataframe(table, hide_index=True, width="stretch", height=380)

        #where the player sits
        st.markdown("## Where this player sits among all players")
        st.caption("PCA squeezes the 9 stats into 2 axes. Each dot is one player at one event (100+ rounds), "
                   "colored by the role they mostly played. The white star is the player being scouted. "
                   "Duelists stand apart, while Initiators and Controllers sit on top of each other. "
                   "That overlap is why the model treats them as one Utility group.")
        pts, sc, pca = role_map_pca(scout_data)
        me_xy = pca.transform(sc.transform(pd.DataFrame([[values[k] for k, _, _ in STATS]], columns=STAT_COLS)))
        fig = px.scatter(pts, x="PC1", y="PC2", color="Main Role", color_discrete_map=ROLE_COLORS,
                         category_orders={"Main Role": ROLE_ORDER}, opacity=0.35, render_mode="webgl",
                         hover_name="Player", hover_data={"Teams": True, "Tournament": True, "PC1": False, "PC2": False})
        fig.update_traces(marker=dict(size=5))
        fig.add_trace(go.Scatter(x=[me_xy[0, 0]], y=[me_xy[0, 1]], mode="markers", name="Scouted player",
                                 marker=dict(symbol="star", size=24, color=WHITE, line=dict(color=DARK, width=2))))
        var = pca.explained_variance_ratio_ * 100
        fig.update_layout(xaxis_title=f"PC1 ({var[0]:.0f}% of variance)", yaxis_title=f"PC2 ({var[1]:.0f}% of variance)",
                          legend_title="")
        st.plotly_chart(style(fig, 560), width="stretch")


def confusion_chart(cm, labels, title):
    cm = np.array(cm)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    text = [[f"{pct[i, j]:.0f}%<br>({cm[i, j]})" for j in range(len(labels))] for i in range(len(labels))]
    fig = go.Figure(go.Heatmap(z=pct, x=labels, y=labels, text=text, texttemplate="%{text}",
                               colorscale=[[0, DARK], [0.5, "#8a2a35"], [1, RED]], showscale=False))
    fig.update_layout(title=title, xaxis_title="predicted", yaxis_title="real")
    fig.update_yaxes(autorange="reversed")
    return fig


#  HOW SURE IS IT TAB
with tab_model:
    try:
        info = get_model_info()
    except requests.exceptions.RequestException:
        info = None
    if info is None:
        st.error(SERVER_DOWN)
    else:
        four = info["four_roles"]
        st.markdown("## How good is the model?")
        st.markdown(f"A random forest learned from **{info['train_rows']:,}** player-events from "
                    f"{info['train_years']} (players with {info['min_rounds']}+ rounds who spent "
                    f"{info['clear_share']}%+ of them in one group). It was then tested on "
                    f"**{info['test_rows']:,}** player-events from {info['test_years']} that it never saw, "
                    f"after the meta had changed.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            lo, hi = info["forest_accuracy_95"]
            tile("Test accuracy", f"{info['forest_accuracy'] * 100:.1f}%", f"95% range {lo * 100:.1f} - {hi * 100:.1f}%")
        with c2:
            tile("Guessing baseline", f"{info['baseline_accuracy'] * 100:.1f}%", f"always say {info['baseline_group']}")
        with c3:
            tile("Logistic regression", f"{info['logreg_accuracy'] * 100:.1f}%", "simpler model, for comparison")
        with c4:
            tile("Brand new players", f"{info['new_player_accuracy'] * 100:.1f}%",
                 f"{info['new_player_rows']} test rows of players not in training")

        st.markdown("## Why 3 groups and not 4 roles?")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = confusion_chart(four["confusion_matrix"], ROLE_ORDER, "First model: the game's 4 roles")
            st.plotly_chart(style(fig, 420), width="stretch")
        with c2:
            cm4 = np.array(four["confusion_matrix"])
            ctrl_as_init = cm4[2, 1] / cm4[2].sum() * 100
            st.markdown(f"""
The first model tried to predict all 4 roles. It was right **{four['accuracy'] * 100:.1f}%** of the time
(guessing: {four['baseline_accuracy'] * 100:.1f}%), but it could not tell Initiators from Controllers:
**{ctrl_as_init:.0f}%** of Controllers were called Initiators.

Both roles play utility and end up with very similar kills, assists and first kills, so the 9 stats
cannot split them. The PCA map on the Scout tab shows the same thing: their dots sit on top of each other.

So the final model groups them as **Utility** and answers a question the stats can answer:
is this player a Duelist, a Sentinel or a Utility player?
""")

        st.markdown("## Final model: where it is right and wrong")
        c1, c2 = st.columns(2)
        with c1:
            fig = confusion_chart(info["confusion_matrix"], GROUP_ORDER, "Confusion matrix, 3 groups (rows = real group)")
            st.plotly_chart(style(fig, 420), width="stretch")
        with c2:
            rep = info["report"]
            pr = pd.DataFrame([{"Group": g, "Measure": m.title(), "Value": rep[g][m] * 100}
                               for g in GROUP_ORDER for m in ["precision", "recall"]])
            fig = px.bar(pr, x="Group", y="Value", color="Measure", barmode="group", text_auto=".0f",
                         color_discrete_sequence=[TEAL, RED])
            fig.update_layout(title="Recall = share of real players found. Precision = share of guesses that were right",
                              yaxis_title="%", yaxis_range=[0, 105], legend_title="", title_font_size=13)
            st.plotly_chart(style(fig, 420), width="stretch")
        st.caption("Duelists and Utility players are found well. Sentinel is the weak spot: only about half of the "
                   "real Sentinels are found, and most of the missed ones are called Utility.")

        st.markdown("## Can you trust the percentages?")
        c1, c2 = st.columns([1.4, 1])
        with c1:
            cal = pd.DataFrame(info["calibration"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0.33, 1], y=[0.33, 1], mode="lines", name="perfect",
                                     line=dict(color=GREY, dash="dash")))
            fig.add_trace(go.Scatter(x=cal["confidence"], y=cal["accuracy"], mode="lines+markers+text",
                                     name="model", text=cal["count"].astype(str), textposition="top left",
                                     line=dict(color=RED, width=3), marker=dict(size=10)))
            fig.update_layout(title="Calibration: how sure the model was vs how often it was right",
                              xaxis_title="model's top probability (average in each group)",
                              yaxis_title="share actually right", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(style(fig, 420), width="stretch")
            st.caption("Numbers on the line = test rows in each group. Close to the dashed line means the "
                       "percentages can be taken at face value. Most answers are 90%+ sure, and those were right "
                       "98% of the time.")
        with c2:
            cf = pd.DataFrame({"Players": ["One clear group", "Flex players"],
                               "Average top probability": [info["avg_confidence_clear"] * 100,
                                                           info["avg_confidence_flex"] * 100]})
            fig = px.bar(cf, x="Players", y="Average top probability", text_auto=".0f",
                         color="Players", color_discrete_sequence=[RED, GREY])
            fig.update_layout(title="Is it less sure about flex players?", showlegend=False, yaxis_range=[0, 100],
                              yaxis_title="%", xaxis_title="")
            st.plotly_chart(style(fig, 420), width="stretch")
            st.caption(f"Flex players ({info['flex_rows']} test rows) spent less than 70% of their rounds in one group. "
                       "The model is less sure about them, which is what it should do.")

        st.markdown("## What the model looks at")
        c1, c2 = st.columns([1, 1.3])
        with c1:
            imp = pd.Series(info["importance"]).sort_values()
            fig = px.bar(x=imp.values * 100, y=imp.index, orientation="h")
            fig.update_traces(marker_color=RED)
            fig.update_layout(title="Accuracy lost when one stat is shuffled", xaxis_title="percentage points",
                              yaxis_title="")
            st.plotly_chart(style(fig, 420), width="stretch")
        with c2:
            gm = pd.DataFrame(info["group_means"]).T.loc[GROUP_ORDER]
            z = (gm - gm.mean()) / gm.std()
            fig = px.imshow(z.T, x=GROUP_ORDER, y=list(gm.columns), aspect="auto",
                            color_continuous_scale=[[0, TEAL], [0.5, DARK], [1, RED]], zmin=-1.2, zmax=1.2)
            fig.update_traces(text=gm.T.round(2).values, texttemplate="%{text}")
            fig.update_layout(title="Average stats of each group (red = highest of the 3)", coloraxis_showscale=False)
            st.plotly_chart(style(fig, 420), width="stretch")

        st.markdown("## Where it fails")
        st.caption("The 10 test cases where the model was most sure and still wrong.")
        mist = pd.DataFrame(info["mistakes"]).head(10)
        mist["Confidence"] = (mist["Confidence"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(mist.rename(columns={"year": "Season", "Teams": "Team", "Main Role": "Real role",
                                          "Group": "Real group"}),
                     hide_index=True, width="stretch")
        st.markdown("""
Most of the confident mistakes are Sentinels called Utility. Many Sentinel players spend the round
holding a site and helping teammates, so their assists and first kills look like an Initiator's or a
Controller's. The model can only see the numbers, not what the player was doing.

**Limits**
- About 9 in 10 right on new data, but Sentinels are found only about half the time.
- It describes a stat profile. It does not replace watching the player.
- Initiators and Controllers are one group, so it cannot tell you which of the two a player is.
- The labels come from agent picks. A player who flexes between groups has no single right answer.
- Stats from fewer than 100 rounds were left out of training, so short events are less reliable.
- Rows with no KAST % in the source data (for example Masters Shanghai 2024) could not be used.
- The meta changes every year. A model trained on older years may drift as agents are added or changed.
""")


#  TAB 0: OVERVIEW
with tab0:
    year = st.segmented_control("Season", YEARS, default=YEARS[-1])
    if year is None:
        year = YEARS[-1]

    yr_agents = overall[overall["year"] == year].groupby("Agent")["Pick Rate"].mean().sort_values(ascending=False)
    top_agent = yr_agents.index[0]
    yr_maps = maps_total[maps_total["year"] == year]
    maps_played = yr_maps["Total Maps Played"].sum()
    atk = (yr_maps["Attacker Win %"] * yr_maps["Total Maps Played"]).sum() / maps_played
    yr_events = EVENTS[EVENTS["Tournament"].isin(yr_maps["Tournament"])].sort_values("order")

    yr_players = player_summary(players[players["year"] == year])
    best = yr_players[yr_players["Rounds"] >= 100].sort_values("Rating", ascending=False).iloc[0]

    left, right = st.columns([1, 1.6])
    with left:
        st.markdown(f"### Most picked agent of {year}")
        agent_picture(top_agent, "portrait", 330)
        st.markdown(f"**{nice(top_agent)}** ({ROLES[top_agent]}), picked by **{yr_agents.iloc[0]:.0f}%** "
                    f"of teams on average across the {year} international events.")
    with right:
        c1, c2 = st.columns(2)
        with c1:
            tile("Maps played", f"{maps_played}", f"across {len(yr_events)} international events")
            tile("Players", f"{yr_players.shape[0]}", "played at least one event")
        with c2:
            tile("Attacker win rate", f"{atk:.1f}%", "rounds won by the attacking side")
            tile("Highest rating", best["Player"], f"{best['Team']}, rating {best['Rating']:.2f} (100+ rounds)")
        tile("Host cities", " · ".join(yr_events["City"].tolist()), ", ".join(yr_events["Event"].tolist()))

    c1, c2 = st.columns(2)
    with c1:
        tops = overall.groupby(["year", "Agent"])["Pick Rate"].mean().reset_index()
        tops = tops.sort_values("Pick Rate", ascending=False).drop_duplicates("year").sort_values("year")
        tops["Name"] = tops["Agent"].apply(nice)
        colors = [RED if y == year else "#3a4855" for y in tops["year"]]
        fig = go.Figure(go.Bar(x=tops["year"].astype(str), y=tops["Pick Rate"], marker_color=colors,
                               text=tops["Name"], textposition="outside"))
        fig.update_layout(title="Most picked agent each year (avg pick rate %)", yaxis_range=[0, 100])
        st.plotly_chart(style(fig, 330), width="stretch")
    with c2:
        comp = overall[overall["year"] == year].groupby(["Event", "Role"])["Pick Rate"].sum().div(100)
        comp = comp.groupby("Role").mean().reindex(ROLE_COLORS.keys()).reset_index()
        fig = px.bar(comp, x="Role", y="Pick Rate", color="Role", color_discrete_map=ROLE_COLORS, text_auto=".2f")
        fig.update_layout(title=f"The average {year} team: agents per role", showlegend=False,
                          yaxis_title="agents in a team of 5", yaxis_range=[0, 2.2])
        st.plotly_chart(style(fig, 330), width="stretch")

    with st.expander("About the data"):
        st.markdown("""
- Source: Kaggle dataset *Valorant Champion Tour 2021-2023 Data* (ryanluong1), which now covers 2021-2026 and is scraped from vlr.gg.
- The raw dataset has 6 year folders and 300+ MB of CSVs. `combine_vct.py` keeps the tournament level summary rows
  from 3 files (agent pick rates, map stats, player stats) and joins the years.
- Only the **international events** are used here (2 Masters + Champions each year, 18 events). Regional qualifiers
  are left out because their number changes a lot between years (2021 has 142 tournaments, 2023 has 10).
- Missing values: Masters Shanghai 2024 has no Rating, KAST or headshot % in the source, and Masters Toronto 2025
  is missing them for 10 players. Those values are skipped, not filled in.
- Host cities were added by hand. Pictures come from valorant-api.com.
""")


#  TAB 1: AGENTS
with tab1:
    st.markdown("## The agent meta over time")
    st.caption("Line = average pick rate across that year's 3 international events. "
               "Shaded band = lowest to highest pick rate among those 3 events.")

    default_agents = ["jett", "chamber", "killjoy", "omen"]
    chosen = st.multiselect("Agents", sorted(ROLES.keys()), default=default_agents, format_func=nice)

    band = overall.groupby(["year", "Agent"])["Pick Rate"].agg(["mean", "min", "max"]).reset_index()
    fig = go.Figure()
    palette = px.colors.qualitative.Bold
    for i, ag in enumerate(chosen):
        d = band[band["Agent"] == ag]
        color = palette[i % len(palette)]
        r, g, b = px.colors.hex_to_rgb(color) if color.startswith("#") else px.colors.unlabel_rgb(color)
        fig.add_trace(go.Scatter(x=list(d["year"]) + list(d["year"])[::-1],
                                 y=list(d["max"]) + list(d["min"])[::-1],
                                 mode="lines", fill="toself", fillcolor=f"rgba({r},{g},{b},0.15)", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=d["year"], y=d["mean"], mode="lines+markers", name=nice(ag),
                                 line=dict(color=color, width=3),
                                 customdata=d[["min", "max"]],
                                 hovertemplate=nice(ag) + " %{x}: %{y:.1f}% (range %{customdata[0]}-%{customdata[1]}%)<extra></extra>"))
    fig.update_layout(yaxis_title="pick rate %", xaxis=dict(dtick=1), hovermode="closest")
    st.plotly_chart(style(fig, 450), width="stretch")

    #agent profile
    st.markdown("## Agent profile")
    pick = st.selectbox("Pick an agent", sorted(ROLES.keys()), index=sorted(ROLES.keys()).index("jett"), format_func=nice)
    a_all = overall[overall["Agent"] == pick]
    a_years = a_all.groupby("year")["Pick Rate"].mean()
    a_maps = per_map[(per_map["Agent"] == pick)].groupby("Map")["Pick Rate"].mean().sort_values(ascending=False)
    peak = a_all.sort_values("Pick Rate", ascending=False).iloc[0]

    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        agent_picture(pick, "portrait", 280)
    with c2:
        tile("Role", ROLES[pick], " ")
        tile("Peak pick rate", f"{peak['Pick Rate']:.0f}%", peak["Event"])
        if a_years.max() > 0:
            tile("Best map", a_maps.index[0], f"{a_maps.iloc[0]:.0f}% average pick rate")
        else:
            tile("Best map", "-", "never picked at an international event")
    with c3:
        fig = px.bar(x=a_years.index.astype(str), y=a_years.values, labels={"x": "", "y": "avg pick rate %"})
        fig.update_traces(marker_color=ROLE_COLORS[ROLES[pick]])
        fig.update_layout(title=f"{nice(pick)} pick rate by year", yaxis_range=[0, 100])
        st.plotly_chart(style(fig, 330), width="stretch")

    # role composition
    st.markdown("## How team compositions changed")
    st.caption("Pick rates of all agents in a role added up, divided by 100. "
               "Since every team plays 5 agents, the 4 lines add up to 5 each year.")
    comp = overall.groupby(["year", "Event", "Role"])["Pick Rate"].sum().div(100).reset_index()
    comp = comp.groupby(["year", "Role"])["Pick Rate"].mean().reset_index()
    fig = px.line(comp, x="year", y="Pick Rate", color="Role", markers=True, color_discrete_map=ROLE_COLORS)
    fig.update_traces(line_width=3)
    fig.update_layout(yaxis_title="average agents per team", xaxis=dict(dtick=1))
    st.plotly_chart(style(fig, 400), width="stretch")

    # network
    st.markdown("## Agent network")
    st.caption("Each agent's pick rate on every map of every event in that year is compared with every other agent "
               "(correlation). Green line = picked on the same maps (they go in the same comps). "
               "Red dashed line = when one goes up the other goes down (they replace each other). "
               "Only agents with 5%+ average pick rate are shown.")
    c1, c2, c3 = st.columns(3)
    net_year = c1.select_slider("Year", YEARS, value=2024, key="net_year")
    cutoff = c2.slider("Minimum correlation", 0.3, 0.9, 0.5, 0.05)
    link_type = c3.radio("Show links", ["Played together", "Replace each other", "Both"])

    d = per_map[per_map["year"] == net_year]
    wide = d.pivot_table(index=["Event", "Map"], columns="Agent", values="Pick Rate")
    wide = wide.loc[:, wide.mean() >= 5]
    corr = wide.corr()

    G = nx.Graph()
    G.add_nodes_from(corr.columns)
    for i, a1 in enumerate(corr.columns):
        for a2 in corr.columns[i + 1:]:
            r = corr.loc[a1, a2]
            if link_type == "Played together" and r < 0:
                continue
            if link_type == "Replace each other" and r > 0:
                continue
            if abs(r) >= cutoff:
                G.add_edge(a1, a2, r=r, weight=max(r, 0.01))
    pos = nx.spring_layout(G, weight="weight", seed=7, k=0.9)

    fig = go.Figure()
    mid_x, mid_y, mid_text = [], [], []
    for a1, a2, e in G.edges(data=True):
        x0, y0 = pos[a1]
        x1, y1 = pos[a2]
        same = e["r"] > 0
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#3DDC84" if same else RED, width=1 + 4 * abs(e["r"]),
                                           dash="solid" if same else "dash")))
        mid_x.append((x0 + x1) / 2)
        mid_y.append((y0 + y1) / 2)
        mid_text.append(f"{nice(a1)} + {nice(a2)}: r = {e['r']:.2f}")
    fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", marker=dict(size=10, opacity=0),
                             hovertext=mid_text, hoverinfo="text", showlegend=False))

    for role, color in ROLE_COLORS.items():
        nodes = [n for n in G.nodes if ROLES[n] == role]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                                 name=role, text=[nice(n) for n in nodes], textposition="bottom center",
                                 marker=dict(size=46, color=CARD, line=dict(color=color, width=3)),
                                 hovertext=[f"{nice(n)}: {wide[n].mean():.0f}% avg pick rate" for n in nodes],
                                 hoverinfo="text"))
    for n in G.nodes:
        if n in agent_img:
            fig.add_layout_image(source=agent_img[n]["icon"], x=pos[n][0], y=pos[n][1], xref="x", yref="y",
                                 sizex=0.17, sizey=0.17, xanchor="center", yanchor="middle", layer="above")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(legend=dict(orientation="h", y=-0.05))
    st.plotly_chart(style(fig, 620), width="stretch")
    st.caption(f"Based on {wide.shape[0]} event-map combinations in {net_year}, so treat weak links with care.")

    # heatmap
    st.markdown("## Which agent owns which map")
    hm_year = st.select_slider("Year", YEARS, value=YEARS[-1], key="hm_year")
    d = per_map[per_map["year"] == hm_year]
    hm = d.pivot_table(index="Agent", columns="Map", values="Pick Rate", aggfunc="mean")
    hm = hm[hm.mean(axis=1) >= 5]
    hm = hm.loc[hm.mean(axis=1).sort_values(ascending=False).index]
    hm.index = [nice(a) for a in hm.index]
    fig = px.imshow(hm, text_auto=".0f", aspect="auto", color_continuous_scale=[[0, DARK], [0.5, "#8a2a35"], [1, RED]],
                    labels=dict(color="pick %"))
    fig.update_layout(title=f"Average pick rate % on each map, {hm_year} international events")
    st.plotly_chart(style(fig, 560), width="stretch")


# TAB 2: MAPS
with tab2:
    st.markdown("## The world tour")
    st.caption("Every international event from 2021 to 2026. Circle size = maps played in that city. "
               "Lines connect the events of each year in order.")

    city = maps_total.merge(EVENTS[["Tournament", "City", "lat", "lon"]], on="Tournament")
    city_sum = city.groupby(["City", "lat", "lon"]).agg(maps=("Total Maps Played", "sum"),
                                                         events=("Event", lambda s: "<br>".join(s))).reset_index()
    fig = go.Figure()
    # one clear color per season so the lines can be told apart
    year_colors = ["#2EC4B6", "#F2C14E", "#9B7BFF", "#5BBBFF", "#FF8C42", "#FF4655"]
    for i, y in enumerate(YEARS):
        e = EVENTS[EVENTS["Event"].str.endswith(str(y))].sort_values("order")
        fig.add_trace(go.Scattergeo(lon=e["lon"], lat=e["lat"], mode="lines", name=str(y),
                                    line=dict(width=2, color=year_colors[i]), hoverinfo="skip"))
    # cities that sit close together get their labels pushed to different sides
    label_side = {"Copenhagen": "top center", "Berlin": "middle right", "London": "top left", "Paris": "bottom left",
                  "Madrid": "bottom center", "Istanbul": "middle right", "Shanghai": "middle left",
                  "Seoul": "top center", "Tokyo": "middle right"}
    positions = [label_side.get(c, "top center") for c in city_sum["City"]]
    fig.add_trace(go.Scattergeo(lon=city_sum["lon"], lat=city_sum["lat"], mode="markers+text", text=city_sum["City"],
                                textposition=positions, showlegend=False,
                                marker=dict(size=city_sum["maps"] / 6 + 6, color=RED, line=dict(color=WHITE, width=1)),
                                hovertext=city_sum["City"] + "<br>" + city_sum["events"] + "<br>" +
                                city_sum["maps"].astype(str) + " maps played", hoverinfo="text"))
    fig.update_geos(projection_type="natural earth", showland=True, landcolor=CARD, showocean=True, oceancolor=DARK,
                    showcountries=True, countrycolor="#2c3a47", coastlinecolor="#2c3a47", bgcolor="rgba(0,0,0,0)",
                    showframe=False)
    fig.update_layout(legend_title="Season")
    st.plotly_chart(style(fig, 520), width="stretch")

    ev = st.selectbox("Look at one event", EVENTS["Event"], index=len(EVENTS) - 1)
    ev_ag = overall[overall["Event"] == ev].sort_values("Pick Rate", ascending=False).head(5)
    ev_map = maps_total[maps_total["Event"] == ev].iloc[0]
    cols = st.columns(6)
    with cols[0]:
        tile("Maps played", ev_map["Total Maps Played"], f"attackers won {ev_map['Attacker Win %']:.0f}% of rounds")
    for col, (_, row) in zip(cols[1:], ev_ag.iterrows()):
        with col:
            agent_picture(row["Agent"], "icon", 70)
            st.markdown(f"**{nice(row['Agent'])}**  \n{row['Pick Rate']:.0f}% pick rate")

    # map explorer
    st.markdown("## Map explorer")
    all_maps = sorted(maps_each["Map"].unique())
    mp = st.selectbox("Pick a map", all_maps, index=all_maps.index("Ascent"))
    m = maps_each[maps_each["Map"] == mp]
    m_years = sorted(m["year"].unique())
    m_played = m["Total Maps Played"].sum()
    m_atk = (m["Attacker Win %"] * m["Total Maps Played"]).sum() / m_played
    m_agent = per_map[per_map["Map"] == mp].groupby("Agent")["Pick Rate"].mean().sort_values(ascending=False)

    c1, c2 = st.columns([1.6, 1])
    with c1:
        if mp in map_img:
            st.image(map_img[mp], width="stretch")
    with c2:
        tile("Seasons in the pool", len(m_years), ", ".join(str(y) for y in m_years))
        tile("Maps played", m_played, "at international events")
        side = "attack sided" if m_atk > 50 else "defense sided"
        tile("Attacker win rate", f"{m_atk:.1f}%", side)
        a1, a2 = st.columns([1, 2])
        with a1:
            agent_picture(m_agent.index[0], "icon", 70)
        with a2:
            st.markdown(f"Most picked here: **{nice(m_agent.index[0])}**  \n{m_agent.iloc[0]:.0f}% average pick rate")

    #  map pool
    st.markdown("## The map pool, season by season")
    st.caption("Number of maps played at international events. An empty cell means the map was not played that year.")
    pool = maps_each.pivot_table(index="Map", columns="year", values="Total Maps Played", aggfunc="sum")
    pool = pool.loc[pool.notna().sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(pool, text_auto=".0f", aspect="auto", color_continuous_scale=[[0, "#3a1d26"], [1, RED]],
                    labels=dict(x="", y="", color="maps"))
    fig.update_xaxes(dtick=1, side="top")
    st.plotly_chart(style(fig, 480), width="stretch")

    # attack vs defense
    st.markdown("## Attack or defense sided?")
    sel_years = st.multiselect("Seasons", YEARS, default=YEARS)
    d = maps_each[maps_each["year"].isin(sel_years)].copy()
    d["atk_x_maps"] = d["Attacker Win %"] * d["Total Maps Played"]
    side_df = d.groupby("Map").agg(atk=("atk_x_maps", "sum"), n=("Total Maps Played", "sum")).reset_index()
    side_df["Attacker Win %"] = side_df["atk"] / side_df["n"]
    side_df["diff"] = side_df["Attacker Win %"] - 50
    side_df = side_df.sort_values("diff")
    fig = go.Figure(go.Bar(y=side_df["Map"], x=side_df["diff"], orientation="h",
                           marker_color=[RED if v > 0 else TEAL for v in side_df["diff"]],
                           customdata=side_df[["Attacker Win %", "n"]],
                           hovertemplate="%{y}: attackers win %{customdata[0]:.1f}% (%{customdata[1]} maps)<extra></extra>"))
    fig.update_layout(xaxis_title="attacker round win % minus 50  (left = defense sided, right = attack sided)")
    st.plotly_chart(style(fig, 450), width="stretch")


# TAB 3: PLAYERS
with tab3:
    c1, c2 = st.columns(2)
    yr_range = c1.slider("Seasons", int(YEARS[0]), int(YEARS[-1]), (int(YEARS[0]), int(YEARS[-1])))
    min_rounds = c2.slider("Minimum rounds played", 50, 1000, 300, 50)

    p = players[(players["year"] >= yr_range[0]) & (players["year"] <= yr_range[1])]
    summary = player_summary(p)
    summary = summary[summary["Rounds"] >= min_rounds].reset_index(drop=True)
    if summary.shape[0] < 10:
        st.warning("Not enough players with this many rounds. Lower the minimum rounds or pick more seasons.")
        st.stop()
    st.caption(f"{summary.shape[0]} players with {min_rounds}+ rounds at international events in "
               f"{yr_range[0]}-{yr_range[1]}. Stats are averaged over their events, weighted by rounds.")

    # leaderboard
    st.markdown("## Leaderboard")
    sort_by = st.radio("Sort by", ["Rating", "ACS", "K/D", "ADR", "First Kills/Round"], horizontal=True)
    board = summary.sort_values(sort_by, ascending=False).head(25)
    st.dataframe(
        board[["Player", "Team", "Events", "Rounds", "Rating", "ACS", "K/D", "ADR", "KAST %", "HS %", "First Kills/Round"]],
        hide_index=True, width="stretch",
        column_config={
            "Rating": st.column_config.ProgressColumn("Rating", format="%.2f", min_value=0.8, max_value=1.4),
            "ACS": st.column_config.ProgressColumn("ACS", format="%.0f", min_value=150, max_value=280),
            "K/D": st.column_config.NumberColumn(format="%.2f"),
            "ADR": st.column_config.NumberColumn(format="%.0f"),
            "KAST %": st.column_config.NumberColumn(format="%.0f"),
            "HS %": st.column_config.NumberColumn(format="%.0f"),
            "First Kills/Round": st.column_config.NumberColumn(format="%.3f"),
        })

    #  radar
    st.markdown("## Head to head")
    st.caption("Each axis is a percentile: 90 means better than 90% of the players in the table above.")
    radar_stats = ["Rating", "ACS", "K/D", "ADR", "KAST %", "HS %", "First Kills/Round", "Assists/Round"]
    pct = summary[["Player"] + radar_stats].copy()
    for s in radar_stats:
        pct[s] = summary[s].rank(pct=True) * 100

    names = summary.sort_values("Rating", ascending=False)["Player"].tolist()
    c1, c2 = st.columns(2)
    p1 = c1.selectbox("Player 1", names, index=0)
    p2 = c2.selectbox("Player 2", names, index=1)

    fig = go.Figure()
    for name, color in [(p1, RED), (p2, TEAL)]:
        row = pct[pct["Player"] == name].iloc[0]
        values = [row[s] for s in radar_stats]
        fig.add_trace(go.Scatterpolar(r=values + [values[0]], theta=radar_stats + [radar_stats[0]], fill="toself",
                                      name=name, line=dict(color=color, width=2), opacity=0.7))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 100], gridcolor="#2c3a47", tickvals=[25, 50, 75], tickfont_size=9),
                                 angularaxis=dict(gridcolor="#2c3a47")),
                      legend=dict(orientation="h", y=-0.1))

    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.plotly_chart(style(fig, 480), width="stretch")
    with c2:
        compare = summary[summary["Player"].isin([p1, p2])].set_index("Player").loc[[p1, p2]]
        show = compare[["Team", "Events", "Rounds"] + radar_stats].round(2).T
        st.dataframe(show.astype(str), width="stretch", height=430)
        if compare["Rating"].isna().any():
            st.caption("No Rating in the source data for this player's events (Masters Shanghai 2024).")

    #  PCA
    st.markdown("## Playstyle map (PCA)")
    st.caption("8 stats squeezed down to 2 axes with PCA. Players close together play in a similar way. "
               "Arrows show which stat pulls players in which direction. Color = the role they mostly played.")
    features = ["ACS", "Kills/Round", "Assists/Round", "ADR", "First Kills/Round", "First Deaths/Round", "KAST %", "HS %"]
    pca_df = summary.dropna(subset=features).reset_index(drop=True)
    X = StandardScaler().fit_transform(pca_df[features])
    pca = PCA(n_components=2)
    xy = pca.fit_transform(X)
    pca_df["PC1"] = xy[:, 0]
    pca_df["PC2"] = xy[:, 1]
    var = pca.explained_variance_ratio_ * 100

    highlight = st.selectbox("Find a player", ["(none)"] + sorted(pca_df["Player"].tolist()))
    fig = px.scatter(pca_df, x="PC1", y="PC2", color="Main Role", hover_name="Player",
                     hover_data={"Team": True, "ACS": ":.0f", "PC1": False, "PC2": False},
                     color_discrete_map=ROLE_COLORS, category_orders={"Main Role": ROLE_ORDER})
    fig.update_traces(marker=dict(size=9, line=dict(color=DARK, width=1)))

    scale = np.abs(xy).max() * 0.8
    for i, f in enumerate(features):
        lx, ly = pca.components_[0, i] * scale, pca.components_[1, i] * scale
        fig.add_annotation(x=lx, y=ly, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowcolor=WHITE, arrowwidth=1.5, opacity=0.8)
        fig.add_annotation(x=lx * 1.12, y=ly * 1.12, text=f, showarrow=False, font=dict(size=11, color=WHITE))
    if highlight != "(none)":
        h = pca_df[pca_df["Player"] == highlight]
        fig.add_trace(go.Scatter(x=h["PC1"], y=h["PC2"], mode="markers+text", text=h["Player"],
                                 textposition="top center", showlegend=False,
                                 marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=WHITE, width=3))))
    fig.update_layout(xaxis_title=f"PC1 ({var[0]:.0f}% of variance)", yaxis_title=f"PC2 ({var[1]:.0f}% of variance)")
    st.plotly_chart(style(fig, 600), width="stretch")
    st.caption(f"{pca_df.shape[0]} players. Players with missing KAST or headshot % were left out. "
               f"The two axes together explain {var.sum():.0f}% of the variation in the 8 stats.")

st.markdown("---")
st.caption("Data: Kaggle, ryanluong1 (scraped from vlr.gg). Images: valorant-api.com. "
           "Valorant and all game art Riot Games. Made for DATS 6401, George Washington University.")
