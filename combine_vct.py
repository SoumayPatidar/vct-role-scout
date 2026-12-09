# combine_vct.py
# Combines the VCT 2021-2026 files into 3 clean CSV files:
#   agents_all.csv, maps_all.csv, players_all.csv
# Run this once from the folder that holds the Kaggle "archive" folder.
# The app and the model only use the 3 output files.

import pandas as pd

DATA_FOLDER = "archive"
OUT_FOLDER = "data"
years = [2021, 2022, 2023, 2024, 2025, 2026]

# The 3 international events of each year (Masters, Lock-In and Champions)
international = [
    "Valorant Champions 2021",
    "Valorant Champions Tour Stage 2: Masters Reykjavík",
    "Valorant Champions Tour Stage 3: Masters Berlin",
    "Valorant Champions 2022",
    "Valorant Champions Tour Stage 1: Masters Reykjavík",
    "Valorant Champions Tour Stage 2: Masters Copenhagen",
    "Valorant Champions 2023",
    "Champions Tour 2023: Lock-In Sao Paulo",
    "Champions Tour 2023: Masters Tokyo",
    "Valorant Champions 2024",
    "Champions Tour 2024: Masters Madrid",
    "Champions Tour 2024: Masters Shanghai",
    "Valorant Champions 2025",
    "Valorant Masters Bangkok 2025",
    "Valorant Masters Toronto 2025",
    "Valorant Champions 2026",
    "Valorant Masters Santiago 2026",
    "Valorant Masters London 2026",
]

# Role of every agent (from valorant-api.com)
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


def percent_to_number(column):
    # "46%" -> 46.0
    return pd.to_numeric(column.astype(str).str.replace("%", "").str.strip(), errors="coerce")


def tournament_level(df):
    # Keep only the rows that summarise the whole tournament
    return df[(df["Stage"] == "All Stages") & (df["Match Type"] == "All Match Types")].copy()


# 1. Agents
def combine_agents():
    agent_list = []
    for y in years:
        df = pd.read_csv(f"{DATA_FOLDER}/vct_{y}/agents/agents_pick_rates.csv")
        df = tournament_level(df)
        df["year"] = y
        df["Agent"] = df["Agent"].str.lower()
        df["Pick Rate"] = percent_to_number(df["Pick Rate"])
        df = df[["year", "Tournament", "Map", "Agent", "Pick Rate"]]
        agent_list.append(df)

    agents = pd.concat(agent_list, ignore_index=True)
    agents["International"] = agents["Tournament"].isin(international)
    agents.to_csv(f"{OUT_FOLDER}/agents_all.csv", index=False)
    print("agents_all.csv:", agents.shape)


#  2. Maps
def combine_maps():
    map_list = []
    for y in years:
        df = pd.read_csv(f"{DATA_FOLDER}/vct_{y}/agents/maps_stats.csv")
        df = tournament_level(df)
        df["year"] = y
        df["Attacker Win %"] = percent_to_number(df["Attacker Side Win Percentage"])
        df["Defender Win %"] = percent_to_number(df["Defender Side Win Percentage"])
        df = df[["year", "Tournament", "Map", "Total Maps Played", "Attacker Win %", "Defender Win %"]]
        map_list.append(df)

    maps = pd.concat(map_list, ignore_index=True)
    maps["International"] = maps["Tournament"].isin(international)
    maps.to_csv(f"{OUT_FOLDER}/maps_all.csv", index=False)
    print("maps_all.csv:", maps.shape)


# 3. Players
player_columns = ["Rounds Played", "Rating", "Average Combat Score", "Kills:Deaths",
                  "Average Damage Per Round", "Kills Per Round", "Assists Per Round",
                  "Kills", "Deaths", "Assists", "First Kills", "First Deaths"]


def main_role(per_agent):
    # per_agent has one row per player, tournament and agent, with the rounds played on that agent.
    # For each player and tournament: the % of rounds on each role,
    # the Main Role (the role with the most rounds) and Role Share (its %).
    per_agent = per_agent.copy()
    per_agent["Role"] = per_agent["agent_name"].str.lower().map(ROLES)
    keys = ["Tournament", "Player", "Teams"]
    rounds = per_agent.pivot_table(index=keys, columns="Role", values="Rounds Played", aggfunc="sum", fill_value=0)
    rounds = rounds.reindex(columns=["Duelist", "Initiator", "Controller", "Sentinel"], fill_value=0)
    share = (rounds.div(rounds.sum(axis=1), axis=0) * 100).round(1)
    out = share.add_suffix(" %")
    out["Main Role"] = rounds.idxmax(axis=1)
    out["Role Share"] = share.max(axis=1)
    return out.reset_index()


def combine_players():
    player_list = []
    for y in years:
        df = pd.read_csv(f"{DATA_FOLDER}/vct_{y}/players_stats/players_stats.csv", low_memory=False)
        df = tournament_level(df)

        if y >= 2024:
            # 2024+ files split players by agent, map and side
            df = df[(df["Map"] == "All Maps") & (df["Side"] == "Both")]
            per_agent = df[df["Agent"] != "All Agents"].rename(columns={"Agent": "agent_name"})
            df = df[df["Agent"] == "All Agents"].copy()
        else:
            # 2021-2023 files have one row per agent plus one row with all agents together.
            # Rows with a single agent are the per agent rows.
            per_agent = df[~df["Agents"].str.contains(",")].rename(columns={"Agents": "agent_name"})
            # The overall row is the one with the most rounds (and the most agents listed).
            df["agent_count"] = df["Agents"].str.count(",")
            df = df.sort_values(["Rounds Played", "agent_count"])
            df = df.drop_duplicates(["Tournament", "Player", "Teams"], keep="last")

        df["year"] = y
        df["KAST %"] = percent_to_number(df["Kill, Assist, Trade, Survive %"])
        df["Headshot %"] = percent_to_number(df["Headshot %"])
        df = df[["year", "Tournament", "Player", "Teams"] + player_columns + ["KAST %", "Headshot %"]]
        df = df.merge(main_role(per_agent), on=["Tournament", "Player", "Teams"], how="left")
        player_list.append(df)

    players = pd.concat(player_list, ignore_index=True)
    players["International"] = players["Tournament"].isin(international)
    players.to_csv(f"{OUT_FOLDER}/players_all.csv", index=False)
    print("players_all.csv:", players.shape)


if __name__ == "__main__":
    combine_agents()
    combine_maps()
    combine_players()
