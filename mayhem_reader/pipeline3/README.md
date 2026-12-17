# Pipeline 3, part 1: regular ARAM baseline

Regular ARAM games (queue 450) from the Riot API, used as the baseline distribution for the Mayhem throw detector and death map.

## Setup, once

1. Sign in at developer.riotgames.com and copy your development key. It expires every 24 hours.
2. In this folder, copy `.env.example` to `.env` and paste the key after `RIOT_API_KEY=`. `.env` is ignored by git.

No packages to install. Both scripts use only the Python standard library.

## Run

```
cd ~/Documents/CS156-ML/mayhem_reader/pipeline3
python3 src/riot_crawl.py --riot-id "SUJIN#KR1" --target 20
python3 src/aram_extract.py
```

The crawl starts from your own ARAM games and spreads to the players in them. It saves each game with its timeline in `data/aram_raw/` and can be stopped with Ctrl+C and restarted. Raising `--target` later carries on from where it stopped. A development key allows about 1,300 games an hour.

`aram_extract.py` writes four anonymized tables to `data/aram/`.

| file | one row per | main columns |
|---|---|---|
| games.csv | game | patch, duration_s, winner, map_id |
| players.csv | player | team, win, champion, kills, deaths, assists, damage, healing, shielding, gold |
| gold.csv | game minute | gold_100, gold_200, lead_100 |
| kills.csv | champion kill | t_s, x, y, victim, killer, assists |

## Privacy

`data/aram_raw/` holds other players' Riot IDs, so it never leaves this computer. The tables in `data/aram/` replace match IDs with a short hash and keep no names or IDs.

## Tests

```
python3 -m unittest discover -s tests
```

They run against a fake API, so they need no key or network.

# Pipeline 3, part 2: Mayhem gold lead from screenshots

Each Mayhem game is two screenshots taken in this order: the 점수판 tab, then the 개요 tab. `collect_shots.py` copies them into `data/mayhem_raw/` (ignored by git, since they show other players' names) in capture order, numbered f01, f02, and so on. Capture order, not file name order, because on macOS "2.50 pm" sorts before "5.14 am".

```
python3 src/collect_shots.py ~/Documents/pipeline3photos
python3 src/mayhem_gold.py
python3 src/mayhem_champions.py
```

needs `opencv-python` and `numpy` (`pip install opencv-python numpy`) and Tesseract (`brew install tesseract`). It writes

| file | one row per | columns |
|---|---|---|
| data/mayhem/gold.csv | graph dot | game, t_s, minute, lead_100 |
| data/mayhem/games.csv | game | length, final lead, my side, my result, winner |
| data/mayhem/players.csv | champion | game, side, champion, match ratio |

`mayhem_champions.py` reuses pipeline 1: its cropper cuts the champion portraits out of each 점수판 and its rendered matcher names them against Data Dragon's icons in `../data/refs`. Every game must show ten different champions. The worst match ratio over 330 portraits is 0.351, the same as pipeline 1's worst on clean screenshots.

The graph is blue side minus red side, the same as `lead_100` in the ARAM tables. The scale changes per game, so Tesseract reads the gridline labels each time. Every game is checked against its scoreboard. The graph's final lead must equal the gap between the two teams' gold totals, and the header's game length must match the dot spacing. A game that fails a check is listed and left out.

The scoreboard always lists your team first, while the graph always plots blue minus red. So your side is blue when the graph's final lead and your team's gold gap have the same sign. With 승리 or 패배 from the header, that gives the winning side.

The reader finds the layout itself (it locates the 챔피언 골드 title and the 1번 팀 label at any scale), so full screen and window captures both work. The game length comes from the dot spacing. The header's mm:ss is a soft check, since Tesseract often reads the separators in that line as digits.

# Champion classes

`data/subclass_lists.txt` holds the wiki's 13 subclass lists. `src/champion_classes.py` rolls them into the 7 classes (Controller, Fighter, Mage, Marksman, Slayer, Tank, Specialist) and writes `data/champion_classes.csv`. A champion in two subclasses counts half in each, so Jhin is half Controller, half Marksman. All 173 champions are covered.

# Pipeline 3, part 3: the three HMMs

`notebooks/pipeline3.ipynb` holds every result and figure. Run it from the `notebooks` folder, about 15 minutes on a laptop CPU. The slow ARAM fits load from `data/models/`; set `REFIT = True` to redo them (about 20 minutes).

Each version comes with and without champion classes. With classes, a game's blue minus red class counts add a drift to every state's mean.

| file | what it does |
|---|---|
| `src/p3data.py` | gold lead curves to per minute changes (k gold per minute, first minute dropped) |
| `src/hmm.py` | Gaussian HMM: forward backward, Viterbi, EM and MAP EM with one prior strength kappa, optional per game covariates |
| `src/p3models.py` | the three versions, leave one game out, kappa by inner cross validation, game bootstrap, ARIMA(p,1,0) |
| `src/lstm.py` | the LSTM forecaster in JAX and optax |
| `data/models/` | ARAM fits for K = 4, 5, 6 and K = 5 with classes, the state count search, the ARAM class validation and the K = 4 and 6 comparisons |
| `figures/` | the notebook's figures |

```
pip install -r requirements.txt
python3 -m unittest discover -s tests
```

21 tests: the crawler against a fake API, the HMM's forward pass and Viterbi against brute force over every path, EM and MAP EM never lowering their objective, both kappa limits, recovering a known class effect, and the forecasting helpers.
