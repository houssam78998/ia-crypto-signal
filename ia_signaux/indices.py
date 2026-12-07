"""Indices : robots des notebooks C2 (équipe de 3) et C3 (équipe de 10), un vote par jour de bourse à la clôture américaine.

Trois cas :
  - "QQQ_achat_seul"  : Nasdaq (fonds QQQ), ACHETER ou DEHORS ;
  - "QQQ_achat_vente" : Nasdaq (fonds QQQ), ACHETER, DEHORS ou VENDRE (pari à la baisse) ;
  - "SPY_achat_seul"  : S&P 500 (fonds SPY), ACHETER ou DEHORS.
Deux équipes : "c2" (3 robots, il faut au moins 2 d'accord) et "c3" (10 robots, il faut plus de la moitié d'accord).
Sans majorité, le signal est DEHORS.
"""
import json, math, os
import numpy as np
import pandas as pd
import requests
import torch, torch.nn as nn
from .commun import MODELES

CAS = {"QQQ_achat_seul": ("QQQ", "achat_seul", False), "QQQ_achat_vente": ("QQQ", "achat_vente", True),
       "SPY_achat_seul": ("SPY", "achat_seul", False)}
NOMS = {"QQQ_achat_seul": "Nasdaq — achat seulement", "QQQ_achat_vente": "Nasdaq — achat et vente", "SPY_achat_seul": "S&P 500 — achat seulement"}
EQUIPES = {"c2": [0, 1, 2], "c3": list(range(10))}
DEBUT_TEST = pd.Timestamp("2026-11-17")       # première décision du test officiel (sert à rejouer la position)
FENETRE, LATENT = 60, 8
SIGNAL = {1: "ACHETER", 0: "DEHORS", -1: "VENDRE"}
_CACHE = {}


class _AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(3, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
                                 nn.Flatten(), nn.Linear(32 * (FENETRE // 2), 64), nn.GELU(), nn.Linear(64, LATENT))
        self.dec = nn.Sequential(nn.Linear(LATENT, 64), nn.GELU(), nn.Linear(64, FENETRE * 3))

    def forward(self, x):
        z = self.enc(x.transpose(1, 2)); return z, self.dec(z).view(-1, FENETRE, 3)


def _base(t):
    b = pd.read_csv(MODELES / "indices" / t / "base.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    return b[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def _yahoo(t):
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}", params={"range": "1y", "interval": "1d"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]; q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"], "Volume": q["volume"]},
                      index=pd.to_datetime(res["timestamp"], unit="s").normalize()).dropna()
    df.index.name = "Date"
    return df.astype(float)


def _databento(t):
    import databento as db
    client = db.Historical(os.environ["DATABENTO_API_KEY"])
    debut = (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - pd.Timedelta(days=200)).isoformat()
    for dataset in ["EQUS.MINI", "DBEQ.BASIC"]:
        try:
            fin = pd.Timestamp(client.metadata.get_dataset_range(dataset=dataset)["end"]).tz_convert(None).isoformat()
            df = client.timeseries.get_range(dataset=dataset, schema="ohlcv-1d", symbols=[t], stype_in="raw_symbol", start=debut, end=fin).to_df().reset_index()
            if len(df):
                df["Date"] = pd.to_datetime(df["ts_event"], utc=True).dt.tz_localize(None).dt.normalize()
                df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                return df.groupby("Date").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).astype(float)
        except Exception:
            continue
    raise RuntimeError("Databento : aucune donnée")


def prix_indice(t, recents=None):
    """Historique complet = fichier de base du paquet (prix des notebooks) + jours récents.
    recents : DataFrame (index Date ; Open, High, Low, Close, Volume) si tu as déjà les prix ; sinon Databento (si la clé
    DATABENTO_API_KEY existe, quelques centimes) puis Yahoo Finance (gratuit)."""
    b = _base(t)
    if recents is None:
        recents = None
        if os.environ.get("DATABENTO_API_KEY"):
            try: recents = _databento(t)
            except Exception: recents = None
        if recents is None:
            recents = _yahoo(t)
    n = recents.copy(); n.index = pd.to_datetime(n.index).normalize()
    maintenant = pd.Timestamp.now(tz="UTC").tz_localize(None)
    n = n[(n.index + pd.Timedelta(hours=22) <= maintenant) & (n["Close"] > 0)]       # seulement les jours de bourse terminés
    commun = n.index.intersection(b.index)
    if len(commun) >= 20:                                       # même échelle que le fichier de base (contrôle + volume)
        ecart = float((n.loc[commun, "Close"] / b.loc[commun, "Close"] - 1).abs().median())
        if ecart > 0.02:
            raise RuntimeError(f"{t} : les prix récents diffèrent de {ecart:.1%} du fichier de base")
        n = n.assign(Volume=n["Volume"] * float((b.loc[commun, "Volume"] / n.loc[commun, "Volume"].replace(0, np.nan)).median()))
    df = pd.concat([b, n[n.index > b.index[-1]]]).sort_index()
    return df[~df.index.duplicated(keep="last")]


def _preparer(t, df):
    c = df["Close"]; r = np.log(c / c.shift()).fillna(0.0).values
    v = pd.Series(r).rolling(63, min_periods=30).std().values
    rng_ = np.log(df["High"] / df["Low"]).values; lv = np.log1p(df["Volume"].values)
    lvz = (lv - pd.Series(lv).rolling(63, min_periods=30).mean().values) / pd.Series(lv).rolling(63, min_periods=30).std().values
    F = np.stack([np.clip(r / v, -8, 8), np.clip(rng_ / v, 0, 20) / 4, np.nan_to_num(np.clip(lvz, -5, 5))], 1).astype(np.float32)
    debut = max(int(np.argmax(~np.isnan(v))) + FENETRE, len(df) - 400)          # 400 derniers jours suffisent
    idx = np.arange(debut, len(df)); dates = df.index[idx]
    W = np.nan_to_num(np.stack([F[i - FENETRE + 1:i + 1] for i in idx]))
    ae = _AE(); ae.load_state_dict(torch.load(MODELES / "indices" / t / "autoencodeur.pt", map_location="cpu")); ae.eval()
    with torch.no_grad(): Z = ae(torch.tensor(W))[0].numpy()
    nm = json.loads((MODELES / "indices" / t / "normalisation.json").read_text())
    Z = ((Z - np.array(nm["moyenne"])) / (np.array(nm["ecart"]) + 1e-6)).clip(-5, 5)
    cs = np.concatenate([[0.0], np.cumsum(r)])

    def cum(k):
        o = np.full(len(r), np.nan); o[k - 1:] = cs[k:] - cs[:-k]; return o
    sma = (c / c.rolling(200).mean() - 1).values
    extra = np.stack([np.clip(r / v, -8, 8), np.clip(cum(5) / (v * np.sqrt(5)), -6, 6), np.clip(cum(21) / (v * np.sqrt(21)), -6, 6),
                      np.clip(cum(63) / (v * np.sqrt(63)), -6, 6), np.clip(np.log(pd.Series(r).rolling(10).std().values / v), -3, 3),
                      np.clip(sma * 5, -3, 3)], 1)
    return dates, np.concatenate([Z, np.nan_to_num(extra[idx])], 1).astype(np.float32), c.values[idx]


def _robots(t, version, equipe):
    from stable_baselines3 import PPO
    k = (t, version, equipe)
    if k not in _CACHE:
        _CACHE[k] = [PPO.load(MODELES / "indices" / t / f"{version}_{s}.zip", device="cpu") for s in EQUIPES[equipe]]
    return _CACHE[k]


def _majorite(votes):
    for c in (1, -1):
        if votes.count(c) * 2 > len(votes): return c
    return 0


def signal_indice(cas="QQQ_achat_vente", equipe="c2", position=None, prix=None):
    """Signal du jour (décision à la clôture du dernier jour de bourse terminé).

    cas      : "QQQ_achat_seul", "QQQ_achat_vente" ou "SPY_achat_seul".
    equipe   : "c2" (3 robots) ou "c3" (10 robots).
    position : ta position actuelle (1 acheté, 0 dehors, -1 vendu). Si None, elle est retrouvée en rejouant les votes
               depuis le début du test officiel (17 nov. 2026), comme l'application.
    prix     : DataFrame des prix récents (index Date ; Open, High, Low, Close, Volume) si tu les as déjà.
    """
    if cas not in CAS: raise ValueError(f"cas doit être parmi {list(CAS)}")
    if equipe not in EQUIPES: raise ValueError("equipe doit être 'c2' ou 'c3'")
    t, version, court = CAS[cas]
    dates, OBS, close = _preparer(t, prix_indice(t, prix))
    robots = _robots(t, version, equipe)

    def voter(i, pos):
        o = np.append(OBS[i], float(pos)).astype(np.float32)
        v = [int(m.predict(o, deterministic=True)[0]) - (1 if court else 0) for m in robots]
        return _majorite(v), v
    if position is None:
        jours = [i for i in range(len(dates)) if dates[i] >= DEBUT_TEST] or [len(dates) - 1]
        pos = avant = 0
        for i in jours:
            avant = pos; pos, votes = voter(i, pos)
    else:
        avant = int(position); pos, votes = voter(len(dates) - 1, avant)
    i = len(dates) - 1
    return {"cas": cas, "nom": NOMS[cas], "equipe": equipe, "robots": len(robots), "symbole": t,
            "signal": SIGNAL[pos], "position": pos, "votes": votes, "position_avant": avant, "change": pos != avant,
            "cloture_de_decision": str(dates[i].date()), "prix": float(close[i]),
            "a_executer": "à l'ouverture du jour de bourse suivant (le test fictif utilise le prix de clôture)"}


def signaux_indices():
    """Les 6 signaux (3 cas × 2 équipes)."""
    return [signal_indice(c, e) for c in CAS for e in EQUIPES]
