# ia_signaux : guide d'intégration

Ce paquet contient **tous les modèles déjà entraînés** du projet « Signal IA », et le code qui calcule leur signal du jour.
Il n'entraîne rien : il charge les modèles et lit les données de marché publiques.

> ⚠️ **Outil de recherche, pas un conseil financier.** Ces modèles sont **encore en test en argent fictif** (verdicts
> en avril–mai 2027). Les résultats passés ne garantissent rien. Teste d'abord en argent fictif dans ton application.

## Nouveautés de la version 1.1 (7 décembre 2026)

1. **Nouveaux modèles : Indices** (Nasdaq et S&P 500), robots des notebooks C2 (3 robots) et C3 (10 robots).
   Fonctions `signal_indice()` et `signaux_indices()`, adresses `/indices` du serveur. Voir les sections 3 et 4.
2. **Test Monte Carlo « chance ou pas ? »** sur 25 robots : voir la section 7. Il dit quels robots font mieux que le hasard.
3. **Correction de la vente à découvert (Crypto v2 « achat et vente »)** : l'ancien calcul surestimait les gains des paris
   à la baisse. **Les signaux ne changent pas**, seulement les chiffres de performance (historique et application).
4. `verifier.py` compare aussi les signaux Indices avec l'application.

Pour passer de la version 1.0 à la 1.1 : remplace tout le dossier `ia_signaux/` par le nouveau (avec `modeles/`).

---

## 1. Ce qu'il y a dans le paquet

```
ia_signaux_paquet/
├── ia_signaux/                 ← le paquet Python à copier dans ton projet
│   ├── __init__.py             ← les fonctions à appeler
│   ├── journalier.py           ← crypto v4 et v5 (bougies journalières)
│   ├── crypto_v2.py            ← robots crypto v2
│   ├── matieres.py             ← robots matières premières
│   ├── indices.py              ← robots Nasdaq / S&P 500 (nouveau)
│   ├── commun.py               ← données Binance, autoencodeur, indicateurs
│   ├── mise_a_jour.py          ← télécharge les nouveaux modèles v4 / v5
│   ├── serveur.py              ← serveur web (pour une application non Python)
│   └── modeles/                ← LES MODÈLES ENTRAÎNÉS
│       ├── v4/modele_cutoff_….pt        5 réseaux (PyTorch) + normalisation
│       ├── v5/modele_cutoff_….pt        5 réseaux (PyTorch) + normalisation
│       ├── crypto_v2/<CRYPTO>/          3 robots PPO par version (.zip) + autoencodeur.pt + normalisation.json
│       ├── matieres/<SI|LE|HG>/         3 robots PPO (.zip) + autoencodeur.pt + normalisation.json
│       └── indices/<QQQ|SPY>/           10 robots PPO par version (.zip) + autoencodeur.pt + normalisation.json + base.csv (historique des prix)
├── exemple.py                  ← affiche tous les signaux du jour
├── verifier.py                 ← compare avec l'application officielle
└── requirements.txt
```

| Modèle | Ce qu'il fait | Marchés | Rythme | Données |
|---|---|---|---|---|
| **v4** | Classe 16 cryptos (hausse attendue sur 7 jours). Si Bitcoin est au-dessus de sa moyenne 100 jours : **top 3 à 33 %** chacune, sinon **100 % USDT** | 16 cryptos Binance | 1 fois par jour, après la clôture de 00:00 UTC | Binance, gratuit |
| **v5** | L'IA donne directement le **% à mettre sur chaque crypto**. Même filtre Bitcoin | 16 cryptos | 1 fois par jour | Binance, gratuit |
| **Crypto v2, achat seulement** | 3 robots votent **ACHETER** ou **DEHORS** | XRP, XLM, SOL, DOT, AVAX | 1 fois par jour (bougie 00:00–04:00 UTC) | Binance, gratuit |
| **Crypto v2, achat et vente** | 3 robots votent **ACHETER**, **DEHORS** ou **VENDRE** (pari à la baisse) | ETH, XRP, ADA, DOGE, SOL, LTC, DOT, AVAX | 1 fois par jour | Binance, gratuit |
| **Matières premières** | 3 robots votent **ACHETER** ou **DEHORS** | Argent (SI), bovins (LE), cuivre (HG) | toutes les 6 bougies de 4 h (environ 1 fois par jour de bourse) | Databento, payant (quelques centimes) |
| **Indices** (nouveau) | 3 ou 10 robots votent. « Achat seulement » : **ACHETER** / **DEHORS** ; « achat et vente » : aussi **VENDRE** | Nasdaq (fonds QQQ), S&P 500 (fonds SPY) | 1 fois par jour de bourse, à la clôture américaine | Yahoo Finance, gratuit (ou Databento si la clé existe) |

---

## 2. Installation (5 minutes)

Python **3.10 à 3.12**.

```bash
cd ia_signaux_paquet
pip install torch --index-url https://download.pytorch.org/whl/cpu    # version légère, sans carte graphique
pip install -r requirements.txt
python exemple.py           # affiche les signaux du jour
python verifier.py          # vérifie qu'ils sont identiques à l'application officielle
```

Pour l'utiliser dans ton projet, copie le dossier `ia_signaux/` (avec `modeles/`) à côté de ton code.

---

## 3. Utilisation en Python

```python
from ia_signaux import signal_v4, signal_v5, signal_crypto_v2, signaux_crypto_v2, signal_matiere

# Crypto v4 : top 3
s = signal_v4()
s["portefeuille"]          # {'BNBUSDT': 33.33, 'BTCUSDT': 33.33, 'TRXUSDT': 33.33}  ou  {'USDT': 100.0}
s["classement"]            # les 16 cryptos triées par score de l'IA
s["filtre_bitcoin_positif"]

# Crypto v5 : répartition
signal_v5()["portefeuille"]     # {'BTCUSDT': 21.4, 'ETHUSDT': 17.5, ...}  ou  {'USDT': 100.0}

# Crypto v2 : une crypto
signal_crypto_v2("XRPUSDT", "achat_seul")
# {'signal': 'ACHETER', 'position': 1, 'votes': [0, 1, 1], 'change': False,
#  'bougie_de_decision': '2026-11-06 00:00:00', 'prix': 1.2072, 'prochaine_decision': '2026-11-07 04:00:00', ...}

# Crypto v2 : toutes les cryptos d'une version, avec la part conseillée (parts égales)
signaux_crypto_v2("achat_vente")

# Matières premières (clé Databento nécessaire)
import os; os.environ["DATABENTO_API_KEY"] = "ta_clé"      # ne jamais l'écrire dans le code publié
signal_matiere("SI")

# Indices (nouveau) : cas "QQQ_achat_seul", "QQQ_achat_vente" ou "SPY_achat_seul" ; équipe "c2" (3 robots) ou "c3" (10 robots)
signal_indice("QQQ_achat_vente", "c2")
# {'nom': 'Nasdaq — achat et vente', 'robots': 3, 'signal': 'ACHETER', 'votes': [1, 1, 1], 'position': 1,
#  'change': False, 'cloture_de_decision': '2026-12-04', 'prix': 649.05, ...}
signaux_indices()          # les 6 signaux (3 cas × 2 équipes)
```

Pour les indices, il faut **plus de la moitié des robots d'accord** (2 sur 3, ou 6 sur 10), sinon le signal est DEHORS.
Si ton application a déjà ses propres prix, passe-les : `signal_indice("SPY_achat_seul", "c2", prix=mon_dataframe)`
(colonnes Open, High, Low, Close, Volume, index = dates).

### La position des robots (important pour Crypto v2 et les matières premières)

Les robots tiennent compte de leur position actuelle (déjà acheté ou non) pour voter. Deux façons de faire :

1. **Ne rien donner** (par défaut) : la fonction **rejoue tous les votes depuis le début du test officiel**, donc elle
   donne exactement le même signal que l'application.
2. **Donner ta position réelle**, par exemple `signal_crypto_v2("XRPUSDT", "achat_seul", position=1)` si tu détiens déjà
   du XRP. C'est le bon choix si ton application gère ses propres positions.

### Quand appeler les fonctions ?

| Modèle | Moment conseillé (UTC) | Exécution de l'ordre |
|---|---|---|
| v4 / v5 | après 00:30 UTC | au prix d'ouverture du jour |
| Crypto v2 | après 04:05 UTC | juste après le vote (prix de la bougie de 04:00) |
| Matières | le soir, après 22:00 UTC (les données CME arrivent avec plusieurs heures de retard) | au prochain prix disponible |
| Indices | les jours de bourse américains, après 22:30 UTC (la bourse ferme à 21:00 UTC en hiver, 20:00 UTC en été) | à l'ouverture du jour de bourse suivant |

Appeler plus souvent ne change rien : la décision ne change qu'une fois par jour.

---

## 4. Application non Python (JavaScript, Android, iOS, PHP…) : le serveur web

Le plus simple est de faire tourner les modèles sur un petit serveur Python et de lire le résultat en JSON :

```bash
pip install fastapi uvicorn
uvicorn ia_signaux.serveur:app --host 0.0.0.0 --port 8000
```

| Adresse | Réponse |
|---|---|
| `GET /v4` | classement + portefeuille v4 |
| `GET /v5` | répartition v5 |
| `GET /crypto_v2/achat_seul` | les 5 signaux « achat seulement » |
| `GET /crypto_v2/achat_vente` | les 8 signaux « achat et vente » |
| `GET /crypto_v2/achat_seul/XRPUSDT?position=1` | une crypto, avec ta position |
| `GET /matieres/SI` | argent (clé Databento sur le serveur) |
| `GET /indices` | les 6 signaux indices (nouveau) |
| `GET /indices/QQQ_achat_vente/c2?position=1` | un cas, une équipe, avec ta position (nouveau) |
| `GET /docs` | page de test interactive |

Exemple JavaScript :
```js
const r = await fetch("http://MON_SERVEUR:8000/crypto_v2/achat_seul");
const signaux = await r.json();      // [{symbole: "XRPUSDT", signal: "ACHETER", votes: [0,1,1], ...}, ...]
```

Pour héberger le serveur, n'importe quel petit serveur Linux suffit (1 Go de mémoire), par exemple un VPS, Render ou Railway.
Le premier appel prend environ 10 à 30 secondes (chargement des modèles et des données), les suivants sont rapides.

---

## 5. Mettre à jour les modèles

- **v4** est réentraîné tous les **28 jours** et **v5** tous les **3 mois** sur le dépôt GitHub du projet. Pour récupérer
  les nouveaux fichiers :
  ```python
  from ia_signaux import mettre_a_jour_modeles
  mettre_a_jour_modeles()          # télécharge seulement les modèles qui manquent
  ```
  Le paquet utilise toujours le modèle le plus récent de son dossier.
- **Crypto v2**, **matières premières** et **indices** ne changent pas pendant le test.

---

## 6. Règles pour passer de vrais ordres (si tu le fais)

- Binance refuse les ordres de moins de **5 USDT**.
- Frais à prévoir : environ **0,1 %** par ordre, plus le glissement de prix.
- « VENDRE » dans Crypto v2 achat et vente = **vente à découvert**. C'est impossible sur Binance au comptant : il faut les
  contrats à terme (futures), très risqués. Les résultats publiés sont fictifs.
- « VENDRE » dans Indices « achat et vente » = parier à la baisse sur le Nasdaq : impossible avec un compte d'actions
  simple (il faut un compte sur marge, des CFD ou des contrats à terme). Le signal ACHETER / DEHORS reste utilisable seul.
- Les montants de l'application officielle sont calculés pour 1 000 $. Applique les **pourcentages** à ton propre capital.

---

## 7. Résultats à connaître (honnêtement)

### Test Monte Carlo « chance ou pas ? » (1er décembre 2026)

Pour chaque robot, on a fabriqué **10 000 faux robots** qui achètent, restent dehors ou vendent **le même temps** que le
vrai robot, mais **au hasard**. On les a comparés sur la période que le robot n'a **jamais vue** pendant l'entraînement.
Sur 25 tests, le hasard seul en ferait passer environ 1 ; **7 passent**, même après la correction pour les tests multiples.

| Verdict | Robots |
|---|---|
| ✅ **Fait mieux que le hasard** | Crypto v4 (bat 99,5 à 100 % des faux robots) · Indices Nasdaq achat et vente (3 et 10 robots) · Argent · Crypto v2 achat et vente LTC et DOT |
| 🟡 **Pas sûr** | Indices S&P 500 achat, 3 robots (94 %) · Bovins · Crypto v2 achat seulement XRP, XLM · Crypto v2 achat et vente XRP, AVAX |
| ❌ **Comme le hasard** | Indices Nasdaq achat seulement (3 et 10 robots) · Indices S&P 500 achat, 10 robots · Cuivre · Crypto v2 achat seulement SOL, DOT, AVAX · Crypto v2 achat et vente ETH, ADA, DOGE, SOL |

Crypto v5 n'a pas été testée (sa courbe historique n'a pas été gardée).

Risque sur 6 mois pour 1 000 $ (5 % des cas les pires / cas moyen / 5 % des cas les meilleurs) :
indices et matières ≈ 870–930 $ / 1 040–1 140 $ / 1 140–1 490 $ ; crypto v4 ≈ 790 / 1 130 / 1 750 $ ;
**une crypto v2 seule ≈ 330–650 $ / 930–1 380 $ / 1 700–4 360 $ : très risqué** (baisse de 40 à 75 % possible).

### Correction « achat et vente » (Crypto v2)

Avec la vente à découvert comptée correctement, le Sharpe historique (2024–2026) baisse : DOT 1,35 → 0,74, XRP 0,80 → 0,39,
AVAX 0,90 → 0,24, LTC 1,19 → 0,69, DOGE 0,66 → 0,20, SOL 0,44 → −0,02, ADA 0,41 → −0,16, ETH 0,21 → 0,03.

### Test en direct, argent fictif (au 6 décembre 2026)

| Modèle | Depuis | Résultat | Acheter et garder |
|---|---|---|---|
| Crypto v4 quotidien | 18 oct. | −3,5 % | Bitcoin −43,5 % |
| Crypto v4 hebdomadaire | 18 oct. | −8,8 % | Bitcoin −43,5 % |
| Crypto v5 | 20 oct. | −16,1 % | Bitcoin −44,8 % |
| Crypto v2 achat seulement | 21 oct. | +0,0 % | −42,0 % |
| Crypto v2 achat et vente | 21 oct. | **+41,5 %** | −42,6 % |
| Argent / bovins / cuivre | 20 oct. | −15,1 % / +3,1 % / −12,9 % | −22,4 % / −5,6 % / −16,1 % |
| Indices (6 portefeuilles) | 17 nov. | de +2,1 % à −2,1 % | Nasdaq −2,1 %, S&P 500 −1,3 % |

Le marché crypto a chuté de plus de 40 % : les robots « achat et vente » ont gagné en pariant à la baisse sur les 8 cryptos.
C'est un très bon début, mais **c'est un seul pari** (les 8 cryptos baissent ensemble) sur **7 semaines** : trop court pour
conclure. Verdicts : avril 2027 (crypto, matières) et mai 2027 (indices).

- Résultats en direct : https://houssam78998.github.io/ia-crypto-signal/
- Code complet, moteurs et rapports : https://github.com/houssam78998/ia-crypto-signal
