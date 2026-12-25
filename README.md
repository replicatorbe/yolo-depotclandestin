# DepotWatch

Détection automatique des **dépôts clandestins** (sacs, cartons, encombrants, pneus…) laissés au
pied d'une bulle à verre ou d'un point d'apport, à partir du flux vidéo de caméras de
vidéosurveillance **existantes**. Conçu pour 1 à 3 caméras, sur processeur seul (sans carte graphique).

Le système **lit** les flux RTSP : il ne modifie ni les caméras ni le VMS.

## Principe

Un dépôt n'est pas reconnu par sa forme (les objets sont trop variés) mais par son
**comportement** : *quelque chose apparaît au sol, la personne repart, la chose reste*.

1. **Référence de scène** : le système apprend l'image de la zone vide et l'adapte lentement
   (éclairage, saisons).
2. **Acteurs** : un modèle YOLO repère les personnes et les véhicules. Tant qu'une personne est
   près de la zone, aucune décision n'est prise (on ne confond pas « je dépose mes bouteilles »
   et « je laisse un sac »). Un véhicule arrivé avec une personne garde la scène « occupée » tant qu'il reste (on décharge souvent à l'abri du coffre) ; un véhicule simplement garé est ignoré.
3. **Objets en observation** : une fois la scène calme, toute région nouvelle dans la zone au
   sol devient un candidat.
4. **Vérification par correspondance d'image** : un candidat présent au même endroit pendant
   `static_seconds` (5 min par défaut) est comparé
   - aux **instantanés de la scène** pris avant son apparition : si la région était déjà ainsi,
     rien n'a été déposé ;
   - au **contour** de la région : un objet réel a ses bords dans l'image actuelle ; un
     « fantôme » (référence apprise sous des phares, objet reparti) les a dans la référence.
   Un candidat qui échoue est intégré à la référence, sans alerte.
5. **Avis de la banque d'images** : la région est soumise au modèle (spécialisé « dépôts » s'il
   est configuré). Objet reconnu → **dépôt confirmé** et notification ; rien de reconnu → dépôt
   **incertain, à vérifier** (visible dans l'interface, sans notification par défaut).
   Un changement d'éclairage global (phares, lampadaires, bascule infrarouge) ou une coupure du
   flux fait passer en **réapprentissage** : la référence n'est fixée qu'une fois l'image stable.
   Sont aussi écartées les **ombres et taches de lumière** (texture du sol conservée) et les régions
   **instables** (feuillage, reflets, flaques : contenu qui change pendant l'observation).
   Une **image dégradée** (buée sur le dôme, éblouissement, image noire) suspend la détection et
   s'affiche dans l'interface ; un événement peut être envoyé (`notifications.camera_events`).
6. **Avant le fait** : la fiche montre la zone 10 min, 3 min et 30 s avant l'apparition puis après (frise de
   gros plans). Si un véhicule cachait la zone, la zone est comparée à une image d'avant ce véhicule : un
   objet déjà là n'est pas un dépôt ; sans image d'avant (véhicule garé dès le démarrage), le dépôt reste
   « à vérifier ».
7. **Preuves** : image avant le passage, image après, image du passage (personne/véhicule),
   image annotée, séquence MP4 du passage. Le type d'objet est estimé si possible (« valise »,
   « pneu »…).
8. **Suivi** : quand l'objet disparaît, l'alerte passe automatiquement à « enlevé ».

### L'image de référence

- **Adaptation continue** : à chaque image analysée, la référence absorbe une petite part de l'image
  actuelle (`background_alpha`, 2 % deux fois par seconde : elle suit soleil, nuages et pluie en ≈ 25 s).
- **Zones suspectes ralenties** : là où l'image diffère nettement de la référence, ce mélange est
  `suspect_slowdown` fois plus lent (≈ 20 min). Un objet pâle ou peu contrasté reste visible assez
  longtemps pour être jugé.
- **Zones protégées** : les candidats en observation, les dépôts connus et les véhicules présents ne
  sont jamais fondus dans la référence.
- **Réapprentissage complet** : au démarrage, après une coupure du flux et lors d'un changement
  d'éclairage global. Ce qui est au sol à ce moment-là fait partie de la scène et ne déclenche pas
  d'alerte. Chaque période sans surveillance (du changement à la reprise) est enregistrée avec son motif
  (démarrage, éclairage, coupure du flux, image dégradée) et résumée dans la synthèse du matin : on voit
  combien de temps la scène n'a pas été surveillée, et à quelle heure (phares au crépuscule, aube).

**Quand un objet est enlevé** (collecte, service propreté) :

- **Dépôt connu du système** : absent pendant `clear_seconds` (60 s), il passe à « enlevé » et son
  emplacement vide est intégré à la référence.
- **Objet déjà présent dans la référence** (là avant le démarrage, jamais signalé) : son départ laisse
  un « trou », c'est-à-dire une différence immobile, qui devient un candidat comme un autre. À
  l'échéance, ce candidat est écarté par la vérification :
  - le sol vide ressemble à un instantané d'avant ;
  - les contours sont dans la référence et non dans l'image : « fantôme » ;
  - pour un petit candidat, le juge n'y voit pas de dépôt.

  La référence est alors recalée sur le sol vide, sans alerte.
- **Limite** : un objet lisse (sac uni) enlevé d'un sol très texturé peut passer le contrôle des
  contours. La décision revient alors au juge, et un score intermédiaire donne une fiche « à
  vérifier » montrant le sol vide, à marquer *Fausse alerte* (cela l'intègre à la référence).

### Les modèles utilisés

Repérer qu'un objet est apparu ne demande aucun modèle : c'est une simple comparaison d'images, faite
avec OpenCV sur l'image réduite à 960×540, deux fois par seconde. Les modèles servent à savoir **qui**
est dans la scène et **ce qu'est** l'objet. Ils tournent en local, sur processeur, et n'envoient rien
à l'extérieur.

| Rôle | Modèle | Quand | Réglage |
|---|---|---|---|
| **Acteurs** : personnes et véhicules | [Ultralytics YOLO26n](https://docs.ultralytics.com/) pré-entraîné sur COCO (80 classes, détection) | chaque image analysée (2/s) | `detector.model` |
| **Étiquette de l'objet** : « pneu », « sac-poubelle »… | YOLO26n affiné en détection sur 8 classes : électroménager, carton, meuble, sac-poubelle, matelas, sac plastique, pneu, conteneur. Entraîné sur Open Images, Roboflow et des objets détourés posés sur la scène (voir plus bas) | à la confirmation | `detector.object_model` |
| **Juge** « dépôt / pas dépôt » | YOLO26s-cls, classifieur à 2 classes (`depot`, `fond`) en 224×224, affiné sur des régions découpées comme en production : dépôts réels et composés, mais aussi ombres, herbe, gravier, bulles, poubelles publiques | à la confirmation | `detector.judge_model` |
| **Plaque** (optionnel) | [fast-alpr](https://github.com/ankandrew/fast-alpr) : détecteur de plaque YOLOv9 et lecteur de caractères, en ONNX | après un dépôt, sur l'enregistrement HD | `hd_plate.*` |

**Le juge.** Il reçoit la région suspecte élargie de moitié pour garder du contexte et répond par une
probabilité « dépôt ». Avec `judge_tta: true`, la région est aussi présentée retournée
horizontalement, et les deux avis sont moyennés. Il prend la décision finale :

- à partir de `judge_accept` (par exemple 0,75) : **dépôt confirmé** ;
- sous `judge_reject` (par exemple 0,05) : **écarté**, sauf si le détecteur reconnaît un objet. Ce
  désaccord donne « à vérifier » ;
- entre les deux, c'est le détecteur qui tranche : objet reconnu → confirmé, sinon « à vérifier ».
  Un objet resté au contact d'un passage peut aussi être confirmé si le juge atteint `judge_link_min`.
- **Petit objet** (sous la surface minimale, `small_area_ratio`) : le juge doit dépasser
  `small_judge_min`, et le dépôt reste au mieux « à vérifier ».

Sans juge configuré, l'étiquette du détecteur décide seule.

**En pratique** :
- les deux modèles « objet » ne sont appelés qu'une fois par candidat, au bout de `static_seconds` ;
- seul le détecteur d'acteurs tourne en continu, d'où le choix de sa version la plus légère (*n*) ;
- un juge plus gros (*s*) ne coûte presque rien, puisqu'il n'est appelé que rarement.

```
RTSP ──► VideoSource ──► CameraController ──► Detector (YOLO) ─┐
                              │                                ▼
                              ├──► SceneMonitor ──► DepositEngine ──► Deposit (SQLite + preuves)
                              │                                            │
                              └──► renderer (image annotée)                ├──► Notifier (webhook / mail / TCP)
                                                                           ▼
                                                              Interface web (FastAPI + Jinja2)
```

## Architecture (MVC)

| Couche | Dossier | Rôle |
|---|---|---|
| Modèles | `depotwatch/models/` | domaine (`BBox`, `Candidate`, `Deposit`…), géométrie des zones, persistance SQLite |
| Vues | `depotwatch/views/` | gabarits HTML, CSS, outil de relevé de zones, rendu des images annotées |
| Contrôleurs | `depotwatch/controllers/` | boucle par caméra (thread) et routes web |
| Services | `depotwatch/services/` | lecture vidéo, détection, référence de scène, machine à états, preuves, notifications, purge |

## Installation (développement, macOS ou Linux)

Prérequis : Python ≥ 3.11 et [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
cp config/config.example.yaml config/config.yaml   # ignoré par git
cp config/.env.example config/.env                 # identifiants, ignoré par git
uv run pytest
```

Le modèle `yolo26n.pt` est téléchargé automatiquement au premier lancement.

## Utilisation

```bash
uv run depotwatch check-camera cam1     # teste le flux, enregistre une image dans data/
uv run depotwatch run                   # analyse + interface sur http://127.0.0.1:8080
uv run depotwatch replay cam1 video.mp4 # rejoue une vidéo (réglages, essais)
```

### Mise en service d'une caméra

1. Ouvrir `http://127.0.0.1:8080/cameras/cam1`.
2. Cliquer sur l'image pour tracer la **zone surveillée** : le sol autour de la bulle, là où les
   objets sont abandonnés. Tracer ensuite les **zones exclues** : les bulles elles-mêmes, une
   poubelle qui bouge, la chaussée.
3. Copier les lignes produites dans `zones` de `config/config.yaml`, redémarrer.
4. Faire un essai : poser un carton au pied de la bulle, s'éloigner, attendre `static_seconds`.

### Réglages principaux (`rules`)

| Paramètre | Défaut | Effet |
|---|---|---|
| `static_seconds` | 300 | durée de présence exigée avant alerte |
| `min_area_ratio` | 0.004 | taille minimale d'un objet (part de la zone surveillée) |
| `diff_threshold` | 28 | sensibilité : plus bas = détecte des objets moins contrastés, plus de fausses alertes |
| `global_change_ratio` | 0.35 | au-delà de cette part de zone modifiée : changement d'éclairage |
| `calm_seconds` | 8 | délai sans personne avant d'analyser la scène |
| `parked_vehicle_s` | 300 | un véhicule arrivé avec une personne garde la scène « occupée » tant qu'il reste (la personne qui décharge est souvent masquée) |
| `clear_seconds` | 60 | absence de l'objet avant de le déclarer « enlevé » |
| `attached_release_s` | 30 | objet au contact d'un véhicule présent (remorque attelée, coffre de toit) : confirmé seulement après ce délai sans contact ; s'il repart avec le véhicule, rien n'est signalé |
| `attached_max_s` | 1800 | véhicule resté plus longtemps au contact : l'objet est transmis, au plus « à vérifier » |
| `long_mask_s` | 600 | véhicule garé au moins ce temps (durée totale de son stationnement), passé sur un objet que le juge voyait déjà avant lui (collecte des bulles) : objet déplacé, écarté ; plus court : « à vérifier » |
| `chroma_gain` | 1.5 | poids de la couleur dans la comparaison à la référence : un objet coloré aussi clair que le sol (bleu, vert sur gravier gris) ressort ; 0 = niveaux de gris seuls |
| `suspect_ratio` | 0.5 | part du seuil de différence au-delà de laquelle un pixel est « suspect » (objet encore trop petit ou trop pâle pour être candidat) |
| `suspect_slowdown` | 50 | les pixels suspects se fondent dans la référence d'autant plus lentement (≈ 20 min au lieu de 25 s) : un objet peu contrasté n'est plus effacé avant d'avoir été jugé ; 1 = ancien comportement |
| `keep_area_factor` | 0.5 | un candidat déjà suivi reste vu tant que sa tache dépasse cette part de la surface minimale (tache qui oscille autour du seuil) ; la création exige toujours la surface minimale |
| `small_area_ratio` | 0 | petits objets (sac isolé) : une région entre cette surface et `min_area_ratio` peut devenir candidate ; elle n'est retenue que si le juge y voit un dépôt, et au plus « à vérifier » (pas d'alerte courriel) ; 0 = désactivé (bulles : 0.0015) |
| `small_judge_min` | 0.5 | avis « dépôt » minimal du juge pour retenir un petit objet ; sans juge, jamais retenu |
| `long_buffer_minutes` | 90 | tampon long (une image / 30 s) : image d'avant un long stationnement et image −10 min |
| `relearn_seconds` | 20 | après un changement global ou une coupure : durée d'image stable exigée avant de reprendre |
| `max_frame_gap_s` | 30 | coupure du flux au-delà de laquelle la référence est réapprise |

Vérification (`verification`) : `match_similarity` (0,75), `ghost_ratio` (1,5), `history_minutes` (30),
`prior_object_min` (0,5 : juge sur l'image d'avant un véhicule qui masquait la zone),
`unrecognized` (`review` | `alert` | `ignore`). Chaque dépôt garde le résumé de sa vérification dans sa fiche.

## Plusieurs sites : catalogue et prospection

Pour choisir les caméras à surveiller sur une mesure plutôt qu'à l'œil :

- `depotwatch milestone-cameras` liste les caméras du VMS (nom, adresse, modèle) à partir de la copie de
  configuration du serveur d'enregistrement (`crosscheck.milestone.config_path`, lecture seule, en mémoire ;
  aucun mot de passe n'est lu).
- `depotwatch prospect --days 14 [--match motif]` relit une image toutes les 5 min (7 h–19 h par défaut) des N derniers jours de
  chaque caméra (caméras de plaques exclues) et compte les objets abandonnés qui restent. La page
  **Prospection** classe les caméras (objets par jour) avec une vignette avant/après par objet. Les jours déjà
  faits ne sont pas relus ; les vignettes suivent la conservation des preuves.
- `depotwatch milestone-cameras --yaml "<nom>" --id <id>` produit le bloc de configuration de la caméra
  retenue (flux, zone image entière à affiner avec `calibrate`, contrôle croisé), à coller dans `config.yaml`.

La piste vidéo de chaque tranche d'enregistrement est détectée automatiquement (`track: auto`), les blocs sont
datés par la liste du dossier (sans les ouvrir) et une image clé tronquée est relue plus largement.

## Supervision (pannes)

Le service surveille ce qui le rendrait aveugle : **caméra injoignable** (aucune image depuis
`monitoring.offline_after_s`, 5 min), **image dégradée**, **disque presque plein** (< 10 % libre),
**lecture de plaques indisponible** (> 15 min) et **contrôle croisé en échec**. Chaque problème donne un seul
message à son apparition et un seul à son retour, avec la durée (« caméra rétablie après 6 h 45 »), par les
canaux configurés (`notifications.system_events`, actif par défaut dès qu'un canal l'est). Tant qu'un problème
dure, une bannière rouge s'affiche et `/api/health` répond **503** : un outil externe (Uptime Kuma, Zabbix…)
peut alerter même si DepotWatch ne peut plus le faire. Sous systemd (`Type=notify`, `WatchdogSec=120`), le
service signale qu'il est vivant toutes les 30 s ; s'il se bloque, il est redémarré.

## Contrôle croisé nocturne (dépôts manqués)

Chaque nuit (`crosscheck.hour`), la journée écoulée est relue dans les **enregistrements du VMS**, en
lecture seule : environ une image toutes les 2,5 min, analysée par le détecteur de time-lapse (objets apparus
qui restent, hors personnes et véhicules, sans ombres ni fantômes). Chaque objet qu'aucune alerte du direct ne
couvre devient un dépôt **« à vérifier »** (« contrôle croisé : non détecté en direct »), sans notification.
Deux cas sont écartés et seulement comptés : un objet qui touche un **dépôt déjà signalé et encore présent**
(quelqu'un fouille ou complète le tas), et un objet **passager**, disparu dix minutes plus tard
(`crosscheck.persist_check_s`) sur les trois images suivantes (personne accroupie non reconnue, caddie).
La page **Contrôle** donne, nuit par nuit, les propositions retrouvées ou manquées, et un **rappel estimé**
(dépôts vus en direct / vus en direct + manqués confirmés). `depotwatch crosscheck --date AAAA-MM-JJ` lance un
contrôle à la main. Sources : `milestone` (blocs d'enregistrement, extra `milestone`) ou `folder` (images
horodatées exportées de n'importe quel VMS). Le système n'archive pas le flux lui-même : il lit le VMS.

## Mesurer la fiabilité

`depotwatch evaluate MANIFESTE.yaml [--json rapport.json]` rejoue des vidéos de référence annotées et
donne dépôts trouvés / manqués, fausses alertes, précision, rappel, délai d'alerte et fausses alertes
par heure, au total et par groupe, ainsi que les candidats écartés par raison.

```yaml
defaults:
  zones: [{kind: watch, points: [[0.05, 0.35], [0.95, 0.35], [0.95, 0.75], [0.05, 0.75]]}]
  rules: {static_seconds: 300}
  tolerance_before_s: 120     # alerte acceptée de 2 min avant…
  tolerance_after_s: 900      # … à 15 min après le moment attendu
items:
  - video: enregistrements/depot.mp4
    start: 2026-10-29T14:40:00+01:00
    fps: 1.43                 # cadence réelle si le fichier en annonce une autre (export de VMS)
    group: {period: day}
    expected: [{at: 2026-10-29T14:42:55+01:00}]   # ou at_s: secondes depuis le début ; bbox optionnelle
  - video: enregistrements/nuit-calme.mp4         # aucun dépôt attendu : toute alerte est fausse
```

Jeu public de référence : `depotwatch mivia-manifest datasets/mivia/test --check-actors` (voir plus bas).
Ces clips courts (≈ 15 s) sont prolongés en figeant la dernière image ; ceux qui finissent avec une
personne ou un véhicule visible (« fin=acteur ») ne peuvent pas être jugés, le chiffre utile est
celui des « fin=libre ». Les vidéos de son propre site restent la mesure de référence.

## Véhicule probable et plaque (optionnel, désactivé par défaut)

Si une caméra de lecture de plaques (application CAMMRA LPR sur Axis) filme l'accès au site,
DepotWatch peut proposer, dans la fiche d'un dépôt confirmé, la ou les plaques lues juste après le
départ du véhicule relié au dépôt (suivi des acteurs).

- **Cadre légal** : associer une plaque à un dépôt est un traitement de données personnelles. N'activer
  `plates.enabled` qu'après validation du délégué à la protection des données (base légale, analyse
  d'impact, personnes autorisées). DepotWatch ne consulte aucun registre d'immatriculation.
- **Collecte** : lecture seule de l'historique de la caméra toutes les minutes. Les lectures non liées à un
  dépôt sont effacées après `retention_hours` (72 h).
- **Identification fiable** : le véhicule d'un dépôt s'arrête, sa plaque doit donc être lue à l'aller puis au
  retour, à un intervalle égal au stationnement observé ; le trafic de passage n'a pas ce comportement. S'y
  ajoutent l'ordre de passage, le type et (de jour) la couleur. Verdict explicite dans la fiche :
  **identifié** (aller-retour exact unique, aucun indice contraire), **probable**, **incertain** ou **aucun** ;
  le système préfère « incertain » à une fausse certitude. `depotwatch plate-scenarios FICHIER.yaml` mesure la
  fiabilité sur des scénarios de référence (0 erreur d'identification exigée).
- **Calage par côté de sortie** : selon le côté par lequel un véhicule quitte l'image, il passe devant la
  caméra de plaques dans un sens et à un délai fixes (à ± 2 s près). `depotwatch calibrate-plates [--save]`
  les mesure (sens, délai, fenêtre, part des véhicules lus) ; le service les recalcule toutes les 6 h. Une plaque
  n'est cherchée que dans cette fenêtre étroite : un véhicule non lu donne « aucune plaque », jamais la plaque
  de la voiture suivante. Côté non calé, ou deux véhicules sortis au même moment : au mieux « incertain ».
- **Avis de l'agent** sur la fiche : « bonne », « mauvaise » ou « aucune de ces plaques » ; une plaque rejetée
  n'est plus montrée ; la fiabilité mesurée (confirmées / rejetées) est affichée. Les lectures « incertaines »
  sont repliées et marquées « non attribuées ».
- `depotwatch identify-vehicle DÉPÔT [--vehicle ID]` : désigner après coup le véhicule de l'auteur (liste des
  véhicules arrêtés autour du dépôt) et recalculer le verdict.
- **Discrétion** : la plaque n'apparaît que dans la fiche du dépôt (jamais dans la liste, l'API générale,
  les notifications ni les journaux) ; chaque consultation est enregistrée.
- `depotwatch check-plates --url …` teste l'accès à la caméra sans afficher de plaque.
- **Vue en temps réel** (`plates.live_view: true`, avec `poll_interval_s: 10`) : page « Plaques » listant
  les dernières lectures, mise à jour automatiquement, consultation tracée. Utile pour vérifier le
  fonctionnement ; à désactiver ensuite si seules les plaques liées à un dépôt doivent être visibles.

## Plaque lue sur la vidéo HD (optionnel, désactivé par défaut)

Seconde source, indépendante de la caméra de plaques (qui ne lit qu'environ 60 % des véhicules) : la caméra du
dépôt enregistre souvent en 4K dans le VMS, et la plaque d'une voiture garée y est lisible.

- `hd_plate.enabled: true` (avec `crosscheck.milestone` renseigné) : quelques minutes après la confirmation d'un
  dépôt, DepotWatch relit (lecture seule) l'enregistrement HD de la visite, image clé par image clé, recadre en
  pleine résolution le véhicule le plus proche de l'objet et y lit la plaque avec un lecteur **local** (extra
  `alpr` : fast-alpr, modèles ouverts, CPU ; aucune image n'est envoyée nulle part).
- Les lectures sont regroupées par véhicule puis **votées caractère par caractère** ; un caractère incertain est
  affiché « ? », jamais deviné. Formats belges reconnus : 1-ABC-123, ABC-123 et 123-ABC (corrige les
  confusions 0/O, 1/I… selon la position).
- Croisement : plaque lue aussi par la caméra de plaques autour de la visite ⇒ **deux sources concordantes** ;
  sinon « lue sur la vidéo HD » (à vérifier) ou « partielle ». Les autres passages compatibles sont listés.
- `depotwatch hd-plate DÉPÔT` : lecture à la demande d'un dépôt existant. Même discrétion que les plaques ANPR.

```bash
uv pip install -e ".[alpr]"
```

## Constat (un seul document pour tous les destinataires)

Depuis la fiche d'un dépôt qualifié « vrai dépôt », section « Constat » :

- **Constat (PDF)** : lieu, date et heure, objet, présence sur place, remarque de l'agent, suites possibles
  (enlèvement ; éléments d'identification à la disposition des services compétents), photos avant/après,
  frise, auteur probable, véhicule et plaque **retenue** seulement (jamais une lecture incertaine ou rejetée par
  un agent), plage de l'enregistrement original à extraire du VMS, empreintes SHA-256.
- **Archive (ZIP)** : le constat, les pièces originales (images, séquence vidéo) et `manifeste-sha256.txt`.
- **Envoi** en un courriel à tous les destinataires `exports.recipients` (service travaux, police…), par le
  serveur SMTP de `notifications.email` ; le sujet ne contient jamais de plaque. Chaque téléchargement et envoi
  est consigné sur la fiche (qui, quand, à qui, empreinte).
- `depotwatch export-dossier N [--out F] [--send]`.

## Interface web

- **Alertes** : liste des dépôts (miniature, caméra, heure, statut), filtres.
- **Dépôt** : avant / après / passage / zone, séquence vidéo, chronologie, qualification
  *Vrai dépôt / Fausse alerte / Enlevé* (une fausse alerte est intégrée à la référence).
- **Caméra** : image en direct annotée et outil de relevé de zones.
- API JSON : `/api/health`, `/api/deposits`, `/api/deposits/{id}`, `POST /api/deposits/{id}/status`.

Par défaut l'interface n'écoute que sur `127.0.0.1`. Pour l'ouvrir au réseau (`web.host: 0.0.0.0`),
`web.username` et `web.password` sont obligatoires (authentification HTTP Basic). Placer un
reverse proxy HTTPS devant si l'accès dépasse le réseau local.

## Notifications (désactivées par défaut)

- **Webhook** : POST JSON (`event`, `deposit_id`, `camera_id`, `appeared_at`, `url`, `text`…). Le champ
  `text` est lisible tel quel par Slack, Mattermost, Rocket.Chat ou Google Chat (Teams exige son propre
  format de carte : non pris en charge).
- **Courriel** SMTP, pour juger d'un coup d'œil sans ouvrir l'interface :
  - dans le corps, une **image de synthèse** : vue d'ensemble avec l'objet apparu dans un cadre rouge,
    entouré d'un cercle s'il est petit, puis gros plans **avant / après** au même cadrage ;
  - le résumé des vérifications : auteur probable, véhicule, modèle, juge. Jamais de plaque ;
  - en pièces jointes : la synthèse, l'image annotée (scène entière, objet en rouge), la frise de gros plans
    (−10 min, −3 min, −30 s, après) et l'image « après » brute ;
  - avec `email.attach_author: true` (désactivé par défaut), l'image de l'auteur probable au moment du
    contact avec l'objet. On y voit une personne identifiable : à n'activer que si les destinataires sont
    habilités à la recevoir.

  Si une image manque, le courriel part quand même avec ce qui existe.
- **TCP** : chaîne texte envoyée à un VMS qui sait déclencher une alarme ou un signet sur
  réception, comme les « generic events » de Milestone XProtect.
- **Synthèse du matin** (`notifications.daily_summary`, désactivée par défaut) : chaque jour à l'heure
  choisie (7 h par défaut, après le contrôle de nuit), un courriel (et le webhook s'il est actif) avec les
  dépôts apparus depuis la synthèse précédente (en direct et par le contrôle de nuit, avec leurs liens), le
  nombre de dépôts encore à qualifier, le résultat du contrôle de nuit, l'état des caméras et les incidents
  de supervision (conservés 90 jours), ainsi que le temps sans surveillance par caméra (nombre de
  réapprentissages, durée, motifs, heure la plus touchée ; pour information). Le courriel a une version HTML
  et montre, sous chaque nouveau dépôt, son **image de synthèse** (vue d'ensemble avec l'objet dans un cadre
  rouge, gros plans avant / après), aussi jointe en `depot-<n°>.jpg` (`daily_summary.max_images`, 6 par
  défaut, les plus récents ; jamais d'image de l'auteur). Sujet « rien à signaler » quand tout va bien : le message prouve
  aussi que le système tourne. Une seule synthèse par jour (redémarrages compris), rattrapée le jour même si
  le service était arrêté, nouvel essai toutes les 15 min en cas d'échec d'envoi. Jamais de plaque.

## Modèle spécialisé « objets de dépôt » (optionnel)

Le modèle COCO de base reconnaît déjà valises, sacs, chaises, canapés, lits, télévisions et
frigos. Pour mieux qualifier les dépôts (sacs-poubelle, cartons, pneus, matelas, électroménager…) :

```bash
# FiftyOne dans un environnement éphémère : ses dépendances entrent en conflit avec l'interface web
uvx --with fiftyone --with pyyaml python scripts/prepare_dataset.py --max-per-class 300   # Open Images V7
ROBOFLOW_API_KEY=... uvx --with roboflow --with pyyaml python scripts/prepare_dataset.py --skip-open-images \
    --roboflow project-elevate-aogxn/illegal-dumping-detection-2-jslqb/1   # optionnel
python scripts/train.py --data datasets/depots/data.yaml --epochs 50
```

Puis `detector.object_model: models/depots.pt` dans la configuration.

### Le juge « dépôt / pas dépôt » et le banc d'essai

Le détecteur d'objets donne une étiquette (« sac », « pneu »…) ; la décision finale peut être confiée
à un **juge** : un classifieur qui reçoit exactement la région suspecte vue au moment de confirmer et
qui a appris aussi ce qui n'est **pas** un dépôt (ombre, herbe, gravier, poubelle publique, bulle).
Les deux modèles ne sont appelés qu'à la confirmation : un modèle plus gros ne coûte presque rien.

```bash
python scripts/sam_cutouts.py --yolo datasets/depots --out datasets/cutouts-sam      # objets détourés (SAM)
depotwatch build-regions --backgrounds fonds/ --test-days 2026-11-30,2026-12-01 \
    --cutouts datasets/cutouts-sam --camera cam1 --openimages datasets/depots --real data   # régions sans fuite
python scripts/experiment.py --variants judge-n,judge-s,det-s --baseline models/depots.pt  # entraîne, compare, installe
depotwatch benchmark-model --judge models/judge-best.pt --det models/depots-best.pt       # banc d'essai
```

Règle du « meilleur » : rappel maximal à précision ≥ 90 % sur les régions de test (fonds et objets
jamais vus à l'entraînement, cas réels), départage par l'AUC puis le temps ; un modèle qui se trompe
sur un cas réel est disqualifié. Puis `detector.judge_model: models/judge-best.pt`.

**Boucle d'amélioration avec les cas réels** : qualifier les alertes dans l'interface (*Vrai dépôt*
/ *Fausse alerte*), puis

```bash
depotwatch export-dataset --merge-with datasets/depots/data.yaml   # écrit datasets/local + datasets/combined.yaml
python scripts/train.py --data datasets/combined.yaml --epochs 50
```

Les vrais dépôts deviennent des exemples positifs, les fausses alertes des images de fond.

Sources publiques utilisables :

| Jeu | Contenu | Licence |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | Tire, Plastic bag, Box, Couch, Bed, Chair, Table, Refrigerator, Washing machine, Television, Waste container… | annotations CC BY 4.0, images CC BY 2.0 |
| [Illegal Dumping Detection 2](https://universe.roboflow.com/project-elevate-aogxn/illegal-dumping-detection-2-jslqb) (Roboflow) | cardboard, garbage bag, mattress… | voir la page du jeu |
| [Illegal Dumping w/o People](https://universe.roboflow.com/project-lvpj5/illegal-dumping-w-o-people-0k00a) (Roboflow) | Box, Chair, Plastic bag, Luggage and bags, Shopping trolley… | CC BY 4.0 |
| [env-tech-enforcement](https://github.com/Yuki416/env-tech-enforcement) | vidéos CCTV routières (car, person, litter, garbage) | voir le dépôt, utile pour valider |

### Images vues par une caméra de surveillance

Les photos d'Open Images sont prises de près ; une caméra de surveillance filme de haut, de loin,
souvent de nuit. Trois sources complètent la banque :

1. **Mivia-IWDD-500** — 500 vidéos réelles de vidéosurveillance (250 dépôts, 250 négatifs difficiles) :
   ```bash
   python scripts/fetch_mivia.py                                  # → datasets/mivia/{train,test}
   depotwatch mivia-propose datasets/mivia/train --data-dir data-review   # objets apparus, hors personnes/véhicules
   depotwatch review --data-dir data-review                       # valider : Vrai dépôt / Fausse alerte
   depotwatch export-dataset --data-dir data-review --out datasets/mivia-yolo
   ```
   Greco A., Ricciardi A. V., Sansone C., Vento B., *Benchmarking illegal waste dumping detection: a public
   video dataset and a reference baseline*, Image and Vision Computing 174 (2026) 106125 —
   [dépôt](https://github.com/MiviaLab/IllegalWasteDumping). Licence non encore fixée par les auteurs :
   usage local d'évaluation et d'entraînement, citer l'article.
2. **Vos propres enregistrements** (export du VMS) : `python scripts/h264_to_mp4.py block*.blk -o x.mp4 --fps …`
   pour les flux H.264 bruts, puis `depotwatch replay` vers une base de revue, `review`, `export-dataset`.
3. **Images composées** sur votre scène : objets détourés d'Open Images posés au sol, à l'échelle de la
   perspective, avec ombre et rendu caméra (nuit infrarouge, flou, compression) :
   ```bash
   uvx --with fiftyone python scripts/export_cutouts.py --out datasets/cutouts
   python scripts/compose_cctv.py --backgrounds fonds/ --cutouts datasets/cutouts --config config/config.yaml --camera cam1 --n 1000
   ```

Une proposition automatique n'entre jamais dans la banque sans validation humaine.

Les jeux de données et modèles entraînés restent en local (`datasets/`, `models/`, `runs/` sont ignorés par git).

## Déploiement Debian 12/13

```bash
sudo deploy/debian/install.sh            # installation ou mise à jour (relançable)
sudoedit /etc/depotwatch/config.yaml /etc/depotwatch/.env
sudo -u depotwatch env HOME=/var/lib/depotwatch /opt/depotwatch/.venv/bin/depotwatch \
  -c /etc/depotwatch/config.yaml doctor --deep
sudo systemctl enable --now depotwatch
journalctl -u depotwatch -f
```

Le script installe aussi les extras `milestone` et `alpr`, une sauvegarde quotidienne (minuterie
`depotwatch-backup.timer`, 02:30, 14 copies dans `/var/lib/depotwatch/backups`, à recopier hors de la
machine) et lance le diagnostic. Il ne démarre pas le service lors d'une première installation. Internet est
nécessaire pendant l'installation (paquets Python).

Ressources indicatives : 4 cœurs, 4 Go de RAM (analyse en direct, juge, lecture de plaque sur la vidéo HD).
Sur un serveur Intel, l'export OpenVINO (`scripts/train.py --export openvino`) accélère l'inférence.

### Diagnostic (`depotwatch doctor`)

Une ligne OK / ATTENTION / ÉCHEC par point : configuration et secrets, dossier de données et droits, base
(intégrité), modèles (présents, chemins absolus), extras, modèles de lecture de plaque, ffmpeg, fuseau,
disque, ressources, joignabilité des caméras / caméra de plaques / stockage Milestone (SMB 445) / SMTP,
exposition de l'interface. `--deep` teste aussi les identifiants (une image de chaque flux, lecture du
stockage Milestone). Code de sortie 1 s'il reste un ÉCHEC. Aucun secret, aucune plaque n'est affiché.

### Migration depuis une autre machine (ex. Mac de développement)

1. **Arrêter DepotWatch sur l'ancienne machine.** Deux instances en parallèle enverraient chaque alerte et
   chaque contrôle croisé en double, et l'historique se séparerait.
2. Sur l'ancienne machine : `depotwatch migrate-export --out ~/` → un paquet `.tar.gz` (accès réservé au
   compte) avec une copie cohérente de la base (dépôts, plaques liées, lecture HD, calage, avis, traces de
   consultation, constats envoyés), les preuves, les modèles cités par la configuration, les modèles de
   lecture de plaque et la configuration convertie (`data_dir`, chemins de modèles sous
   `/opt/depotwatch/models`), avec les empreintes SHA-256 de chaque fichier.
   - les secrets (`config/.env`) ne sont inclus qu'avec `--with-secrets` ; sinon, copier `.env` à part ;
   - `--with-prospection` ajoute les vignettes de prospection ;
   - noter l'empreinte SHA-256 du paquet affichée à la fin : le manifeste interne protège contre la
     corruption, l'empreinte notée garantit que le paquet n'a pas été modifié en chemin.
3. Copier le paquet sur le serveur (`scp`), puis :
   `sudo deploy/debian/install.sh --bundle depotwatch-migration-….tar.gz --sha256 <empreinte notée>`.
   Le paquet est vérifié avant toute écriture (empreintes, chemins, liens) ; une base ou une configuration
   déjà présente n'est jamais écrasée (`--force` : l'ancienne base est gardée à côté, la configuration
   migrée est écrite en `config.yaml.migration` sinon).
4. `doctor --deep`, puis démarrer le service. Supprimer le paquet des deux machines une fois la reprise
   vérifiée (il contient des données personnelles).

### Accès des agents (HTTPS)

Laisser DepotWatch sur `127.0.0.1` et le publier par un reverse proxy HTTPS restreint au réseau interne
(identifiants alors obligatoires : la configuration est refusée sans `web.username` / `web.password` dès que
`web.public_url` ou `web.allowed_hosts` désigne une adresse publiée) :
exemple commenté dans `deploy/debian/nginx-depotwatch.conf` (`web.username` / `web.password`,
`web.public_url`, `web.allowed_hosts`).

## Sécurité (déploiement)

- Interface : `127.0.0.1` par défaut, contrôle de l'en-tête Host (`web.allowed_hosts`) contre le « DNS
  rebinding » ; ouverte au réseau, identifiants obligatoires **et** reverse proxy HTTPS conseillé (un
  avertissement est journalisé sinon). Protection CSRF (origine vérifiée) et en-têtes de sécurité.
- Modèles : chemins absolus sous `/opt/depotwatch/models` (dossier root) : un `.pt` est chargé par pickle et
  ne doit pas pouvoir être remplacé par le compte du service.
- Service systemd confiné (`ProtectSystem=strict`, filtres d'appels système, aucune capacité, `UMask=0027`) ;
  données sous `/var/lib/depotwatch` en 750.

## Vie privée

Les images de l'espace public sont des données personnelles.
- Seules les preuves des dépôts confirmés sont conservées, puis purgées après `retention_days`
  (30 jours par défaut). Le flux continu n'est jamais archivé par DepotWatch.
- Aucune configuration réelle, aucun identifiant et aucune image ne doivent être versionnés
  (`config/config.yaml`, `config/.env` et `data/` sont ignorés par git).
- L'exploitant reste responsable du cadre légal : déclaration des caméras, finalité, registre
  des traitements, information du public, avis du délégué à la protection des données.

## Licence

[AGPL-3.0](LICENSE), compatible avec la licence de la bibliothèque de détection utilisée (Ultralytics).
