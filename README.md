# VCT Role Scout

DATS 6401 Visualization of Complex Data, final project. Soumay Patidar, George Washington University.

## 1. What the app does

VCT Role Scout helps a Valorant coach or scout read a player's stats. You pick a player from any VCT event
(regional leagues included) or type in the 9 stats from their vlr.gg page, and the app answers three questions:

- **What kind of player do these stats look like?** A Duelist (entry fragger), a Sentinel (anchor) or a Utility
  player (Initiator or Controller), with a probability for each.
- **How sure is the model?** A confidence level, plus how often the model was right in testing when it was that sure.
- **Who plays like this?** The 5 players from international events with the most similar stats.

If the player is in the dataset, the app also compares the group their stats look like with the role they actually
played ("role fit"). A Sentinel whose numbers look like a Duelist's is someone worth a closer look.

**Why 3 groups and not the game's 4 roles?** A first model with all 4 roles was right 69.6% of the time, but it
called 47% of Controllers Initiators: the two roles have almost the same stats. So the final model groups them as
"Utility". The "How sure is it" tab shows both models.

The app has two parts:
- **Server** (FastAPI): loads a trained random forest and answers `POST /predict`. `GET /model-info` returns the test results.
- **Client** (Streamlit): sends the stats to the server and shows the answer. The "How sure is it" tab shows how good
  the model is (confusion matrix, calibration, feature importance, the biggest mistakes). Four more tabs explore the
  data: Overview, Agents, Maps and Players.

Test results (trained on 2021-2024, tested on 2025-2026): **87.9% accuracy** (95% range 86.2 to 89.5%), compared with
59.2% for always guessing the most common group and 86.6% for logistic regression. On players the model never saw
in training: 84.8%.

## 2. Where it runs

- **Online:** https://vct-role-scout-li7vtgkmjgifqhskbnsr3h.streamlit.app/ (the app) and https://vct-role-scout-4.onrender.com/docs (the model server).
  Both use free hosting. The server sleeps after 15 minutes without visitors, so the first load can take about a minute.
- **Locally:** server at http://127.0.0.1:8000 (API docs at http://127.0.0.1:8000/docs), app at http://localhost:8501.

## 3. What is in the repository

```
combine_vct.py          joins the raw Kaggle files (6 year folders) into the 3 CSVs in data/
train_model.py          trains and tests the model, saves it to server/model/
data/
  agents_all.csv        agent pick rates per tournament and map
  maps_all.csv          maps played and attack/defense win % per tournament
  players_all.csv       player stats per tournament, with the % of rounds on each role and the main role
server/
  server.py             FastAPI app (/health, /model-info, /predict)
  test_endpoint.py      quick checks for the server
  model/                role_model.joblib (trained model) and metrics.json (test results)
  requirements.txt
client/
  app.py                Streamlit app
  .streamlit/config.toml  dark theme
  requirements.txt
```

**Data source:** Kaggle, [Valorant Champion Tour 2021-2023 Data](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data)
by ryanluong1, which now covers 2021-2026 and is scraped from vlr.gg. The raw files (300+ MB) are not in this repository.
`combine_vct.py` turns them into the files in `data/`, and you only need it if you want to rebuild those files
(put the Kaggle `archive` folder next to it and run `python combine_vct.py`).

For each player and event, `combine_vct.py` works out the % of rounds played on each role (Duelist, Initiator,
Controller, Sentinel) from the per-agent rows. The model's label is the group with the most rounds
(Utility = Initiator + Controller). Agent roles and event host cities were added by hand. Agent and map pictures load
from [valorant-api.com](https://valorant-api.com). Valorant and its art belong to Riot Games.

## 4. How to run it locally

You need Python 3.10 or newer. Use two terminals.

**Terminal 1: the server**
```
git clone https://github.com/SoumayPatidar/vct-role-scout.git
cd vct-role-scout
pip install -r server/requirements.txt
cd server
uvicorn server:app --port 8000
```
Leave it running. Open http://127.0.0.1:8000/docs to try `/predict` by hand.

**Terminal 2: the client**
```
cd vct-role-scout
pip install -r client/requirements.txt
streamlit run client/app.py
```
The app opens at http://localhost:8501. If the server is not running, the Scout tab says so.

**Optional checks**
- `python test_endpoint.py` in the server folder (with the server running) sends 6 test requests.
- `python train_model.py` in the main folder retrains the model in about 15 seconds and prints all test results.
  Do this if the server warns that your scikit-learn version is different from the one the model was saved with.

## 5. Limits

- About 9 in 10 predictions are right on new data, but Sentinels are the weak spot: only 50% of real Sentinels are
  found, and most of the missed ones are called Utility. Utility players are found 97% of the time, Duelists 83%.
- Initiators and Controllers are one group, so the app cannot tell you which of the two a player is.
- The model describes how a player's numbers look. It does not know which agents they played, and it does not replace
  watching the player.
- The "real" group comes from agent picks. Players who flex between groups have no single right answer, so the model
  was trained only on players who spent 70% or more of their rounds in one group.
- Only events where a player played 100+ rounds were used. Stats from short events are noisy.
- Some events have no KAST % in the source (for example Masters Shanghai 2024), so those rows could not be used.
- The game changes every year (new agents, new maps). The model was tested on 2025-2026 after training on 2021-2024,
  but it may drift as the meta changes again.
- The "most similar pros" list uses plain distance between stats. It does not look at agents, maps or team.

## 6. AI use

I used Claude (Anthropic) as a coding assistant, and it wrote most of the code for the data cleaning, model training, server and Streamlit app. 

The project direction and key decisions were mine: 

-Topic and data: I chose pro Valorant as the subject, found the Kaggle VCT dataset, and decided which files to use across the six seasons. 

-Design: I set the visual direction (a dark, Riot-style dashboard with agent and map art) and asked for chart types that match the course topics. 

-The question: I pushed for a tool with a real user (a scout or coach) instead of a plain classifier. 

-Model decisions: when the first model reached only 69.6%, I questioned the result, compared options, and chose to group Initiators and Controllers into one "Utility" class, which raised accuracy to 87.9%.

-Checking: I required that every number come from the data, asked for a full re-test from a fresh copy, ran the app on my own laptop, and checked the results before submitting.
