"""
Projet final - Emulateur U-Net de descente d'echelle de la temperature a 2 m (tas) sur le SWIO.

Objectif : produire tas a 12 km (ALADIN) a partir de 3 variables a basse resolution (~150 km).

    Entrees (groupe 2) : hursmax, tasmin, sfcWindmax
    Cible              : tas d'ALADIN a 12 km (SWIO12)

Deux cadres d'evaluation :
    - cadre parfait : entrees = variables ALADIN degradees a ~150 km (entrainement + test)
    - cadre GCM     : entrees = variables CNRM-ESM2-1 a ~150 km (test seulement)

Decoupage temporel (feuille de route, section 3) :
    entrainement 1995-1997 + 2015-2017 | validation 1998 + 2018 | test 1999 + 2019

Fichiers d'entree : ceux produits par thredds_download.py
    data/SWIO12/<var>_..._historical-ssp370_..._<periodes>.nc   (RCM, 12 km)
    data/ESM21/<var>_..._historical-ssp370_..._<periodes>.nc    (GCM, ~150 km)

Installation :
    python -m pip install numpy pandas xarray netCDF4 scipy matplotlib tensorflow

Lancement (terminal VS Code, dans le dossier du script) :
    python emulateur_unet_swio.py

Sorties (dossier RESULTATS_DIR) : donnees pretraitees, meilleur modele, figures, tableau de metriques.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# #############################################################################
# #############################################################################
# ##                                                                         ##
# ##   0. CONFIGURATION  -  C'EST ICI QUE TU INDIQUES LES CHEMINS            ##
# ##                                                                         ##
# #############################################################################
# #############################################################################

# >>> A MODIFIER 1/2 : dossier "data" cree par thredds_download.py <<<
# Il contient les sous-dossiers SWIO12 (RCM) et ESM21 (GCM).
# Le r"..." devant le chemin est indispensable sous Windows (a cause des "\").
DATA_DIR = Path(r"C:\Users\Aymane\Documents\Master-Energie\Semestre-1\Methodes-IA\Projet-2\TD_TP_IA\data")

DOSSIER_RCM = DATA_DIR / "SWIO12"   # ALADIN 12 km
DOSSIER_GCM = DATA_DIR / "ESM21"    # CNRM-ESM2-1 ~150 km

# >>> A MODIFIER 2/2 (seulement si besoin) : chemins complets des fichiers <<<
# Par defaut, le script cherche tout seul un fichier "<var>_*.nc" dans chaque dossier.
# S'il en trouve plusieurs (ex. deux telechargements avec des periodes differentes),
# il s'arrete : indique alors ici le chemin complet du bon fichier. Exemple :
#   "tas": r"C:\...\data\SWIO12\tas_SWIO12_..._1995-2004_2015-2024.nc",
FICHIERS_MANUELS = {
    "RCM": {
        "tas":        r"",
        "hursmax":    r"",
        "tasmin":     r"",
        "sfcWindmax": r"",
    },
    "GCM": {
        "hursmax":    r"",
        "tasmin":     r"",
        "sfcWindmax": r"",
    },
}

# Dossier ou sont ecrits les resultats (cree automatiquement, a cote du script)
RESULTATS_DIR = Path(__file__).resolve().parent / "resultats"

# --- Variables -------------------------------------------------------------
VARIABLES_ENTREE = ["hursmax", "tasmin", "sfcWindmax"]   # les 3 variables du groupe
VARIABLE_CIBLE = "tas"

# --- Decoupage temporel (feuille de route, section 3) -----------------------
ANNEES_TRAIN = [1995, 1996, 1997, 2015, 2016, 2017]
ANNEES_VAL = [1998, 2018]
ANNEES_TEST = [1999, 2019]          # annee test passee, annee test future

# --- Domaine SWIO et facteur de degradation ---------------------------------
SWIO_LAT = (-26.0, -11.0)
SWIO_LON = (41.0, 60.5)
FACTEUR = 12                        # 12 km x 12 = ~144 km, proche de la grille du GCM

# --- Apprentissage ------------------------------------------------------------
EPOCHS = 10                        # maximum : l'early stopping arrete avant
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
PATIENCE = 10                       # epoques sans progres avant l'arret
FILTRES_BASE = 32                   # 32 -> 64 -> 128 -> 256 dans le U-Net

# --- Comportement du script ---------------------------------------------------
REFAIRE_PRETRAITEMENT = False       # True : relit les NetCDF meme si le cache existe
REENTRAINER = False                 # True : reentraine meme si un modele existe deja
AFFICHER_FIGURES = False            # True : ouvre les figures (sinon PNG seulement)
N_MIN_JOURS = 20                    # mois incomplets ecartes des climatologies
GRAINE = 42

# #############################################################################
# Fin de la configuration : en principe, rien a modifier en dessous.
# #############################################################################

import matplotlib  # noqa: E402
if not AFFICHER_FIGURES:
    matplotlib.use("Agg")           # pas de fenetre : les figures sont enregistrees
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # nanmean sur blocs vides

FICHIER_CACHE = RESULTATS_DIR / "donnees_pretraitees.npz"
FICHIER_NORM = RESULTATS_DIR / "statistiques_normalisation.npz"
FICHIER_MODELE = RESULTATS_DIR / "meilleur_unet.keras"
FICHIER_HISTORIQUE = RESULTATS_DIR / "historique_entrainement.json"
TOUTES_ANNEES = sorted(set(ANNEES_TRAIN + ANNEES_VAL + ANNEES_TEST))


# =============================================================================
# 1. LECTURE DES FICHIERS
# =============================================================================

def trouver_fichier(source, var):
    """Chemin du fichier NetCDF de `var` pour la source "RCM" ou "GCM"."""
    manuel = FICHIERS_MANUELS[source].get(var)
    if manuel:
        chemin = Path(manuel)
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier indique dans FICHIERS_MANUELS introuvable : {chemin}")
        return chemin

    dossier = DOSSIER_RCM if source == "RCM" else DOSSIER_GCM
    if not dossier.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {dossier}\n"
            f"-> Corrige DATA_DIR dans la section CONFIGURATION en haut du script.")
    # "tas_*.nc" ne capture pas "tasmin_..." : le "_" suit directement le nom.
    candidats = sorted(dossier.glob(f"{var}_*.nc"))
    if len(candidats) != 1:
        liste = "\n   ".join(str(c) for c in candidats) or "(aucun)"
        raise FileNotFoundError(
            f"{len(candidats)} fichier(s) trouve(s) pour {var} ({source}) dans {dossier} :\n   {liste}\n"
            f"-> Indique le bon chemin dans FICHIERS_MANUELS['{source}']['{var}'].")
    return candidats[0]


def ouvrir(source, var):
    """Ouvre un fichier, met le temps a minuit et ne garde que les annees utiles."""
    chemin = trouver_fichier(source, var)
    print(f"   [{source}] {var:<11} <- {chemin.name}")
    ds = xr.open_dataset(chemin)
    if var not in ds:
        raise KeyError(f"La variable {var} n'est pas dans {chemin.name} (contenu : {list(ds.data_vars)})")

    temps = ds.indexes["time"]
    if isinstance(temps, xr.CFTimeIndex):          # calendrier non standard
        temps = temps.to_datetimeindex()
    ds = ds.assign_coords(time=pd.DatetimeIndex(temps).normalize())
    ds = ds.sel(time=~ds.indexes["time"].duplicated())
    return ds.sel(time=ds.time.dt.year.isin(TOUTES_ANNEES))


def noms_lat_lon(ds):
    for la, lo in (("lat", "lon"), ("nav_lat", "nav_lon"), ("latitude", "longitude")):
        if la in ds.variables and lo in ds.variables:
            return la, lo
    raise KeyError(f"Coordonnees lat/lon introuvables (variables : {list(ds.variables)})")


def grille_2d(ds):
    """Latitude et longitude en 2D (dims y, x), que la grille soit reguliere ou curviligne."""
    la, lo = noms_lat_lon(ds)
    lat, lon = ds[la], ds[lo]
    if lat.ndim == 1:
        lat, lon = xr.broadcast(lat, lon)
        lat, lon = lat.transpose(la, lo), lon.transpose(la, lo)
    return lat, lon


def moyenne_par_blocs(arr, f=FACTEUR):
    """Degrade (..., H, W) en (..., H/f, W/f) par moyenne sur des blocs f x f."""
    *debut, h, w = arr.shape
    blocs = arr.reshape(*debut, h // f, f, w // f, f)
    return np.nanmean(blocs, axis=(-3, -1))


# =============================================================================
# 2. PRETRAITEMENT : domaine SWIO, alignement des dates, construction de X et Y
# =============================================================================

def pretraiter():
    print("\n== 2. Pretraitement ==")
    print("Fichiers utilises :")
    rcm = {v: ouvrir("RCM", v) for v in [VARIABLE_CIBLE] + VARIABLES_ENTREE}
    gcm = {v: ouvrir("GCM", v) for v in VARIABLES_ENTREE}

    # --- A. Domaine SWIO sur la grille ALADIN -------------------------------
    # On garde le plus petit rectangle d'indices qui couvre la boite SWIO, puis on
    # le rogne a un multiple de FACTEUR pour que les blocs de degradation tombent juste.
    ref = rcm[VARIABLE_CIBLE]
    lat2d, lon2d = grille_2d(ref)
    dim_y, dim_x = lat2d.dims
    dedans = ((lat2d >= SWIO_LAT[0]) & (lat2d <= SWIO_LAT[1]) &
              (lon2d >= SWIO_LON[0]) & (lon2d <= SWIO_LON[1])).values
    lignes = np.where(dedans.any(axis=1))[0]
    colonnes = np.where(dedans.any(axis=0))[0]
    ny = (lignes[-1] - lignes[0] + 1) // FACTEUR * FACTEUR
    nx = (colonnes[-1] - colonnes[0] + 1) // FACTEUR * FACTEUR
    decoupe = {dim_y: slice(lignes[0], lignes[0] + ny), dim_x: slice(colonnes[0], colonnes[0] + nx)}
    lat_hr = lat2d.isel(decoupe).values.astype(np.float64)
    lon_hr = lon2d.isel(decoupe).values.astype(np.float64)
    print(f"\nGrille ALADIN SWIO : {ny} x {nx} pixels a 12 km  ->  {ny // FACTEUR} x {nx // FACTEUR} a ~150 km")

    # --- B. Dates communes a toutes les variables ALADIN ----------------------
    dates = rcm[VARIABLE_CIBLE].indexes["time"]
    for v in VARIABLES_ENTREE:
        dates = dates.intersection(rcm[v].indexes["time"])
    manquantes = [a for a in TOUTES_ANNEES if a not in set(dates.year)]
    if manquantes:
        raise ValueError(f"Annees absentes des fichiers ALADIN : {manquantes}. "
                         f"Verifie les periodes telechargees ou ANNEES_TRAIN/VAL/TEST.")
    print(f"Jours ALADIN retenus : {len(dates)} ({dates[0].date()} -> {dates[-1].date()})")

    def lire_rcm(v):
        da = rcm[v][v].sel(time=dates).isel(decoupe).transpose("time", dim_y, dim_x)
        return da.values.astype(np.float32)

    # --- C. Cible Y : tas ALADIN 12 km ----------------------------------------
    Y = lire_rcm(VARIABLE_CIBLE)[..., np.newaxis]                      # (T, H, W, 1)

    # --- D. Entree du cadre parfait : variables ALADIN degradees a ~150 km -----
    # La reinterpolation sur la grille 12 km est faite par la 1re couche du U-Net
    # (interpolation bilineaire fixe, voir construire_unet) : ca evite de stocker
    # des tableaux 144 fois plus gros en memoire.
    X_parfait = np.stack([moyenne_par_blocs(lire_rcm(v)) for v in VARIABLES_ENTREE], axis=-1)

    # --- E. Entree du cadre GCM : CNRM-ESM2-1 interpole au centre des blocs ----
    # On interpole le GCM aux memes points que les blocs ALADIN degrades : les deux
    # cadres ont ainsi exactement la meme grille d'entree. Annees de test seulement.
    lat_lr, lon_lr = moyenne_par_blocs(lat_hr), moyenne_par_blocs(lon_hr)
    dates_test = dates[dates.year.isin(ANNEES_TEST)]
    for v in VARIABLES_ENTREE:
        dates_test = dates_test.intersection(gcm[v].indexes["time"])
    print(f"Jours de test communs ALADIN / GCM : {len(dates_test)}")

    X_gcm = []
    for v in VARIABLES_ENTREE:
        ds = gcm[v]
        la, lo = noms_lat_lon(ds)
        ds = ds.sortby(la).sortby(lo)
        lon_pts = lon_lr % 360 if float(ds[lo].max()) > 180 else lon_lr
        marge = 3.0   # degres autour du domaine, pour interpoler sans effet de bord
        ds = ds.sel({la: slice(lat_lr.min() - marge, lat_lr.max() + marge),
                     lo: slice(lon_pts.min() - marge, lon_pts.max() + marge)})
        da = ds[v].sel(time=dates_test).load()
        da = da.interp({la: xr.DataArray(lat_lr, dims=("yb", "xb")),
                        lo: xr.DataArray(lon_pts, dims=("yb", "xb"))}, method="linear")
        X_gcm.append(da.transpose("time", "yb", "xb").values.astype(np.float32))
    X_gcm = np.stack(X_gcm, axis=-1)

    # --- F. Controle des unites : RCM et GCM doivent etre comparables ---------
    print("\nUnites (doivent etre identiques entre RCM et GCM) :")
    for v in VARIABLES_ENTREE:
        u_r = rcm[v][v].attrs.get("units", "?")
        u_g = gcm[v][v].attrs.get("units", "?")
        alerte = "" if u_r == u_g else "   <-- ATTENTION, unites differentes"
        print(f"   {v:<11} RCM : {u_r:<8} GCM : {u_g:<8}{alerte}")

    for d in list(rcm.values()) + list(gcm.values()):
        d.close()

    RESULTATS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FICHIER_CACHE, X_parfait=X_parfait, X_gcm=X_gcm, Y=Y,
                        dates=dates.values, dates_test_gcm=dates_test.values,
                        lat_hr=lat_hr, lon_hr=lon_hr)
    print(f"Donnees pretraitees enregistrees : {FICHIER_CACHE}")


def charger_donnees():
    if REFAIRE_PRETRAITEMENT or not FICHIER_CACHE.exists():
        pretraiter()
    else:
        print(f"\n== 2. Pretraitement : cache trouve, relecture de {FICHIER_CACHE.name} ==")
        print("   (mettre REFAIRE_PRETRAITEMENT = True pour relire les NetCDF)")
    d = np.load(FICHIER_CACHE, allow_pickle=True)
    return {k: d[k] for k in d.files}


# =============================================================================
# 3. DECOUPAGE TEMPOREL ET NORMALISATION (statistiques de l'entrainement seulement)
# =============================================================================

def preparer(d):
    print("\n== 3. Decoupage et normalisation ==")
    dates = pd.DatetimeIndex(d["dates"])
    annees = dates.year
    i_train = np.where(annees.isin(ANNEES_TRAIN))[0]
    i_val = np.where(annees.isin(ANNEES_VAL))[0]
    i_test = np.where(annees.isin(ANNEES_TEST))[0]

    X, Y = d["X_parfait"], d["Y"]
    x_moy = np.nanmean(X[i_train], axis=(0, 1, 2))
    x_std = np.nanstd(X[i_train], axis=(0, 1, 2)) + 1e-6
    y_moy = float(np.nanmean(Y[i_train]))
    y_std = float(np.nanstd(Y[i_train])) + 1e-6
    np.savez(FICHIER_NORM, x_moy=x_moy, x_std=x_std, y_moy=y_moy, y_std=y_std)

    def norm_x(a):   # GCM et ALADIN degrade : memes statistiques (celles d'ALADIN train)
        return np.nan_to_num((a - x_moy) / x_std, nan=0.0).astype(np.float32)

    def norm_y(a):
        return np.nan_to_num((a - y_moy) / y_std, nan=0.0).astype(np.float32)

    # Cadre GCM : la reference est tas ALADIN aux memes dates que les entrees GCM
    dates_gcm = pd.DatetimeIndex(d["dates_test_gcm"])
    i_gcm = dates.get_indexer(dates_gcm)

    p = {
        "X_train": norm_x(X[i_train]), "Y_train": norm_y(Y[i_train]),
        "X_val": norm_x(X[i_val]), "Y_val": norm_y(Y[i_val]),
        "X_test_parfait": norm_x(X[i_test]), "dates_test_parfait": dates[i_test],
        "Y_test_parfait": Y[i_test, ..., 0],                   # en K, non normalise
        "X_test_gcm": norm_x(d["X_gcm"]), "dates_test_gcm": dates_gcm,
        "Y_test_gcm": Y[i_gcm, ..., 0],
        "y_moy": y_moy, "y_std": y_std,
        "lat_hr": d["lat_hr"], "lon_hr": d["lon_hr"],
        "masque_valide": np.all(np.isfinite(Y[..., 0]), axis=0),
    }
    print(f"   Entrainement : {len(i_train)} jours  {ANNEES_TRAIN}")
    print(f"   Validation   : {len(i_val)} jours  {ANNEES_VAL}")
    print(f"   Test         : {len(i_test)} jours (parfait), {len(i_gcm)} jours (GCM)  {ANNEES_TEST}")
    print(f"   Entree X : {p['X_train'].shape[1:]}   Cible Y : {p['Y_train'].shape[1:]}")
    return p


# =============================================================================
# 4. ARCHITECTURE U-NET
# =============================================================================

def bloc_residuel(x, filtres):
    """Deux convolutions 3x3 + connexion residuelle (raccourci 1x1)."""
    raccourci = layers.Conv2D(filtres, 1, padding="same")(x)
    y = layers.Conv2D(filtres, 3, padding="same")(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filtres, 3, padding="same")(y)
    y = layers.BatchNormalization()(y)
    y = layers.Add()([y, raccourci])
    return layers.Activation("relu")(y)


def construire_unet(forme_entree, forme_sortie, niveaux=3):
    """
    forme_entree : (h, w, canaux) a ~150 km     forme_sortie : (H, W) a 12 km

    Entree ~150 km
      -> reinterpolation bilineaire sur la grille 12 km (couche fixe, non entrainee)
      -> encodeur (blocs residuels + MaxPooling)
      -> goulot
      -> decodeur (Conv2DTranspose + connexions de saut vers l'encodeur)
      -> convolution 1x1 : tas a 12 km
    """
    h, w, _ = forme_entree
    H, W = forme_sortie
    assert (h * FACTEUR, w * FACTEUR) == (H, W), "grilles incoherentes entre entree et cible"

    entree = layers.Input(forme_entree)
    x = layers.UpSampling2D(size=FACTEUR, interpolation="bilinear", name="reinterpolation_12km")(entree)

    # Le U-Net divise la taille par 2 a chaque niveau : on complete par des zeros
    # jusqu'a un multiple de 2**niveaux, puis on retire ce bord a la fin.
    m = 2 ** niveaux
    ph, pw = (-H) % m, (-W) % m
    bord = ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2))
    x = layers.ZeroPadding2D(bord)(x)

    sauts = []
    for i in range(niveaux):                         # encodeur
        x = bloc_residuel(x, FILTRES_BASE * 2 ** i)
        sauts.append(x)
        x = layers.MaxPooling2D(2)(x)

    x = bloc_residuel(x, FILTRES_BASE * 2 ** niveaux)   # goulot

    for i in reversed(range(niveaux)):               # decodeur
        x = layers.Conv2DTranspose(FILTRES_BASE * 2 ** i, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, sauts[i]])      # connexion de saut
        x = bloc_residuel(x, FILTRES_BASE * 2 ** i)

    x = layers.Cropping2D(bord)(x)
    sortie = layers.Conv2D(1, 1, activation="linear", name="tas_12km")(x)
    return models.Model(entree, sortie, name="unet_swio")


# =============================================================================
# 5. ENTRAINEMENT (cadre parfait uniquement)
# =============================================================================

def entrainer(p):
    print("\n== 5. Entrainement ==")
    if FICHIER_MODELE.exists() and not REENTRAINER:
        print(f"   Modele existant reutilise : {FICHIER_MODELE.name} (REENTRAINER = True pour recommencer)")
        historique = json.loads(FICHIER_HISTORIQUE.read_text()) if FICHIER_HISTORIQUE.exists() else None
        return tf.keras.models.load_model(FICHIER_MODELE), historique

    tf.keras.utils.set_random_seed(GRAINE)
    modele = construire_unet(p["X_train"].shape[1:], p["Y_train"].shape[1:3])
    modele.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="mse", metrics=["mae"])
    modele.summary()

    rappels = [
        tf.keras.callbacks.ModelCheckpoint(FICHIER_MODELE, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=PATIENCE // 2, min_lr=1e-6, verbose=1),
    ]
    h = modele.fit(p["X_train"], p["Y_train"], validation_data=(p["X_val"], p["Y_val"]),
                   epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=rappels, verbose=2)
    historique = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    FICHIER_HISTORIQUE.write_text(json.dumps(historique, indent=1))
    return tf.keras.models.load_model(FICHIER_MODELE), historique


# =============================================================================
# 6. PREDICTIONS SUR LE TEST, DANS LES DEUX CADRES
# =============================================================================

def predire(modele, p):
    print("\n== 6. Predictions sur le test ==")

    def en_celsius(y_norm):
        return y_norm[..., 0] * p["y_std"] + p["y_moy"] - 273.15

    cadres = {}
    for nom, cle in (("parfait", "parfait"), ("GCM", "gcm")):
        pred = en_celsius(modele.predict(p[f"X_test_{cle}"], batch_size=BATCH_SIZE, verbose=0))
        ref = p[f"Y_test_{cle}"] - 273.15
        dates = p[f"dates_test_{cle}"]
        for annee in ANNEES_TEST:
            sel = dates.year == annee
            cadres[(nom, annee)] = {"pred": pred[sel].astype(np.float64),
                                    "ref": ref[sel].astype(np.float64),
                                    "dates": dates[sel]}
        print(f"   Cadre {nom:<8}: {pred.shape[0]} jours predits")
    return cadres


# =============================================================================
# 7. METRIQUES ET FIGURES (feuille de route, section 6)
# =============================================================================

SAISONS = {"DJF": [12, 1, 2], "JJA": [6, 7, 8], "Annee": list(range(1, 13))}
# Hemisphere sud : DJF = ete austral, JJA = hiver austral.
# Sur une annee civile de test, DJF = janvier, fevrier et decembre de cette annee.


def climatologie(champ, dates, mois_saison):
    """Moyenne de chaque mois, puis moyenne non ponderee des mois de la saison."""
    moyennes = [champ[dates.month == m].mean(axis=0) for m in mois_saison
                if (dates.month == m).sum() >= N_MIN_JOURS]
    return np.mean(moyennes, axis=0)


def wasserstein(pred, ref):
    """W1 pixel par pixel : ecart moyen entre valeurs journalieres triees (en degC)."""
    return np.abs(np.sort(pred, axis=0) - np.sort(ref, axis=0)).mean(axis=0)


def enregistrer(fig, nom):
    chemin = RESULTATS_DIR / nom
    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    print(f"   Figure : {chemin.name}")
    if AFFICHER_FIGURES:
        plt.show()
    plt.close(fig)


def tracer_carte(ax, champ, p, **kw):
    champ = np.where(p["masque_valide"], champ, np.nan)
    im = ax.pcolormesh(p["lon_hr"], p["lat_hr"], champ, shading="auto", **kw)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude (degE)")
    ax.set_ylabel("Latitude (deg)")
    return im


def figure_apprentissage(historique):
    if not historique:
        print("   Pas d'historique d'entrainement : courbes non tracees.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = range(1, len(historique["loss"]) + 1)
    for ax, cle, titre in ((axes[0], "loss", "Perte (MSE)"), (axes[1], "mae", "MAE")):
        ax.plot(ep, historique[cle], label="entrainement")
        ax.plot(ep, historique[f"val_{cle}"], label="validation")
        ax.set_title(titre + " - donnees normalisees")
        ax.set_xlabel("Epoque")
        ax.grid(alpha=0.3)
        ax.legend()
    enregistrer(fig, "fig1_courbes_apprentissage.png")


def figure_pdf(cadres):
    fig, axes = plt.subplots(1, len(ANNEES_TEST), figsize=(6 * len(ANNEES_TEST), 4.5), sharey=True)
    rng = np.random.default_rng(GRAINE)
    for ax, annee in zip(np.atleast_1d(axes), ANNEES_TEST):
        courbes = {"ALADIN 12 km (cible)": cadres[("parfait", annee)]["ref"],
                   "U-Net, cadre parfait": cadres[("parfait", annee)]["pred"],
                   "U-Net, cadre GCM": cadres[("GCM", annee)]["pred"]}
        tout = np.concatenate([c[np.isfinite(c)].ravel() for c in courbes.values()])
        grille = np.linspace(tout.min() - 1, tout.max() + 1, 300)
        for (nom, c), style in zip(courbes.items(), ("k-", "C0--", "C3-")):
            v = c[np.isfinite(c)].ravel()
            v = rng.choice(v, size=min(50_000, v.size), replace=False)
            ax.plot(grille, gaussian_kde(v)(grille), style, lw=2, label=nom)
        ax.set_title(f"Test {annee}")
        ax.set_xlabel("tas (degC)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Densite de probabilite")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Distribution de tas journaliere (tous pixels, tous jours)")
    enregistrer(fig, "fig2_pdf_tas.png")


def figure_wasserstein(cartes_w1, p):
    vmax = np.nanpercentile(np.concatenate([c[p["masque_valide"]] for c in cartes_w1.values()]), 99)
    fig, axes = plt.subplots(2, len(ANNEES_TEST), figsize=(6 * len(ANNEES_TEST), 9), squeeze=False)
    for i, cadre in enumerate(("parfait", "GCM")):
        for j, annee in enumerate(ANNEES_TEST):
            w1 = cartes_w1[(cadre, annee)]
            im = tracer_carte(axes[i, j], w1, p, cmap="YlOrRd", vmin=0, vmax=vmax)
            axes[i, j].set_title(f"Cadre {cadre} - {annee}\nW1 moyen = {w1[p['masque_valide']].mean():.2f} degC")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Distance de Wasserstein W1 (degC)")
    enregistrer(fig, "fig3_wasserstein.png")


def figure_biais(cartes_biais, p):
    vmax = np.nanpercentile(np.abs(np.concatenate(
        [c[p["masque_valide"]] for (_, _, s), c in cartes_biais.items() if s != "Annee"])), 99)
    for k, cadre in enumerate(("parfait", "GCM")):
        fig, axes = plt.subplots(len(ANNEES_TEST), 2, figsize=(12, 4.5 * len(ANNEES_TEST)), squeeze=False)
        for i, annee in enumerate(ANNEES_TEST):
            for j, saison in enumerate(("DJF", "JJA")):
                b = cartes_biais[(cadre, annee, saison)]
                v = b[p["masque_valide"]]
                im = tracer_carte(axes[i, j], b, p, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                axes[i, j].set_title(f"{annee} - {saison}\nbiais moyen = {v.mean():+.2f}, "
                                     f"MAE = {np.abs(v).mean():.2f} degC")
        fig.colorbar(im, ax=axes, shrink=0.6, label="Biais U-Net - ALADIN (degC)")
        fig.suptitle(f"Biais saisonnier, cadre {cadre}")
        enregistrer(fig, f"fig{4 + k}_biais_saisonnier_{cadre}.png")


def evaluer(cadres, historique, p):
    print("\n== 7. Metriques et figures ==")
    cartes_w1, cartes_biais, lignes = {}, {}, []
    for (cadre, annee), c in cadres.items():
        cartes_w1[(cadre, annee)] = wasserstein(c["pred"], c["ref"])
        for saison, mois in SAISONS.items():
            sel = c["dates"].month.isin(mois)
            biais = (climatologie(c["pred"], c["dates"], mois) -
                     climatologie(c["ref"], c["dates"], mois))
            cartes_biais[(cadre, annee, saison)] = biais
            w1 = wasserstein(c["pred"][sel], c["ref"][sel])
            v = p["masque_valide"]
            lignes.append({"cadre": cadre, "annee": annee, "saison": saison,
                           "biais_moyen_degC": biais[v].mean(),
                           "MAE_biais_degC": np.abs(biais[v]).mean(),
                           "W1_moyen_degC": w1[v].mean()})

    tableau = pd.DataFrame(lignes).round(3)
    tableau.to_csv(RESULTATS_DIR / "metriques.csv", index=False)
    print(tableau.to_string(index=False))
    print("   Tableau : metriques.csv")

    figure_apprentissage(historique)
    figure_pdf(cadres)
    figure_wasserstein(cartes_w1, p)
    figure_biais(cartes_biais, p)


# =============================================================================
# PROGRAMME PRINCIPAL
# =============================================================================

def main():
    print("Emulateur U-Net de descente d'echelle - tas sur le SWIO")
    print(f"TensorFlow {tf.__version__} | GPU : {'oui' if tf.config.list_physical_devices('GPU') else 'non (CPU)'}")
    RESULTATS_DIR.mkdir(parents=True, exist_ok=True)

    donnees = charger_donnees()          # sections 1-2
    p = preparer(donnees)                # section 3
    modele, historique = entrainer(p)    # sections 4-5
    cadres = predire(modele, p)          # section 6
    evaluer(cadres, historique, p)       # section 7
    print(f"\nTermine. Resultats dans : {RESULTATS_DIR}")


if __name__ == "__main__":
    main()
