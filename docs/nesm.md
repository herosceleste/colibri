# NESM NEXT GEN MycNA et Colibri

Cette intégration expérimentale anticipe les experts de la couche suivante d'un
modèle **Mixture of Experts** (MoE). Elle est désactivée par défaut. Le modèle
garde son routeur, ses poids et ses scores. Colibri peut demander au système
de commencer à lire certains poids pendant le calcul de la couche courante.

MycNA apprend hors ligne sur des traces locales. La commande `coli nesm` exporte
les prédictions sous forme de table. Le moteur C lit cette table une fois au
démarrage. Il n'exécute aucun réseau Python pendant le décodage. La table est
fixe jusqu'à la prochaine compilation. Seule la suspension des prélectures
s'adapte pendant la session. Cette mémoire concerne le routage des experts,
pas le contenu des conversations.

## Essai sur Linux

Depuis la racine du dépôt, avec un modèle Qwen MoE local compatible avec
`qwen36`, un environnement Python Colibri et une copie autorisée du paquet
`nesm-mycna` 0.2 disposant de NumPy, adaptez les deux chemins ci-dessous.
La copie de MycNA reste à l'extérieur de Colibri. Le moteur seul peut utiliser
un plan existant sans ce paquet.

```bash
MODEL=/chemin/vers/le-modele-qwen-moe
MYCNA=/chemin/vers/la-copie-locale-de-mycna
make -C c qwen36
umask 077
WORK=$(mktemp -d "$HOME/colibri-nesm.XXXXXX")
echo "$WORK"

# 1. Enregistrer une génération représentative sur un moteur local neuf.
COLI_LOOKUP=0 ROUTE_TRACE="$WORK/qwen.nesm.trace" \
  python3 c/coli run --model "$MODEL" --temp 0 --ngen 256 \
  "Décris le parcours d'une requête dans un serveur HTTP."

# 2. Entraîner MycNA et comparer ses propositions aux deux références.
PYTHONPATH="$MYCNA/src${PYTHONPATH:+:$PYTHONPATH}" \
  python3 c/coli nesm --model "$MODEL" --trace "$WORK/qwen.nesm.trace" \
  --predictor mycna --budget 2 --steps 200 --seed 0 --out "$WORK/mycna"

# 3. Comparer les mêmes entrées, sans trace, avec et sans prélecture.
PROMPT="Comment mesurer la latence de ce serveur sous charge ?"
COLI_LOOKUP=0 PROF=1 python3 c/coli run --model "$MODEL" --temp 0 --ngen 128 "$PROMPT"
COLI_LOOKUP=0 PROF=1 COLI_NESM_PLAN="$WORK/mycna/nesm.plan" \
  python3 c/coli run --model "$MODEL" --temp 0 --ngen 128 "$PROMPT"
```

Utilisez un nouveau processus moteur à chaque essai. Un serveur déjà lancé
conserve ses variables d'environnement. Pour revenir au comportement initial,
retirez `COLI_NESM_PLAN` et relancez le moteur. `COLI_LOOKUP=0` désactive les
propositions spéculatives de Qwen pour faciliter la comparaison.

Sans MycNA, on peut tester le moteur avec les transitions observées ou la
fréquence par couche. Ces deux références n'ont besoin que de Python standard
avec des dimensions explicites. Le prédicteur par défaut signale toute
dépendance manquante.

```bash
for METHOD in transition frequency; do
  python3 c/coli nesm --model "$MODEL" --trace "$WORK/qwen.nesm.trace" \
    --predictor "$METHOD" --budget 2 --out "$WORK/$METHOD"
done
```

## Lire les résultats

- `nesm.json` donne les scores sur les 20 % de transitions les plus récentes.
  Les 80 % précédentes servent à l'apprentissage. Les trois méthodes utilisent
  les mêmes couples connus (couche, premier expert sélectionné). Un couple
  inconnu ne produit aucune proposition. `precision` compte la fraction des
  propositions réellement sélectionnées, `covered` les transitions ayant reçu
  une proposition. Regardez aussi `hits_per_transition` pour tenir compte des
  abstentions. Une trace peut contenir des séquences répétées. Validez ensuite
  sur d'autres tâches et d'autres textes.
- `nesm.plan` contient uniquement la table du prédicteur choisi. Le moteur
  indique sur la sortie d'erreur le nombre de propositions émises (`hints`),
  évaluées (`scored`), retenues par le routeur (`selected`) et les visites
  suspendues (`paused`). Ces compteurs ne mesurent ni les lectures réalisées
  ni les succès du cache. Après au moins 32 propositions évaluées avec moins
  de 25 % de précision, la couche concernée attend 16 visites avant de réessayer.
- `nesm.start` compte les sélections observées sur **toute** la trace à une
  ligne par appel. Il est indépendant du plan. Sur les moteurs qui chargent
  [l'historique natif](routing-telemetry.md), `COLI_USAGE_START` permet de
  l'utiliser en l'absence d'historique local. Gardez cette option désactivée
  pendant la comparaison des prédicteurs.

Répétez les essais en alternant leur ordre. Comparez les jetons, les temps de
réponse, les jetons par seconde, les lectures et la RAM avec le même contexte,
le même nombre de threads et le même état initial des caches. La prélecture
peut ralentir un SSD déjà saturé. Elle ne réduit pas la taille du modèle et ne
réserve aucune VRAM. Sur un modèle miniature à poids aléatoires, on vérifie
surtout que la génération reste identique.

## Portée et limites

Le chemin visé est le décodage à une ligne avec routage côté hôte. Les chemins
résidents sur GPU, les lots, les couches denses et certains formats ne passent
pas par ces points de lecture. Un tenseur absent ne déclenche aucune lecture.

| Identifiant de famille | Chemin de prélecture |
|---|---|
| `qwen36` | GGUF ou experts fusionnés, hors QPack |
| `qwen38` | Experts int4 avec cache par expert et prélecture active |
| `glm` | Prélecture native GLM, selon le mode de lecture |
| `glm53`, `kimi`, `mimo`, `olmoe` | Tenseurs individuels indexés par expert |
| `inkling` | Experts GGUF individuels |
| `deepseek_v4` | Chemin hôte à une ligne du magasin d'experts à chaud |
| `deepseek_v41` | Experts individuels du réseau principal hors GGUF |

Si la configuration locale est atypique, remplacez `--model` par les trois
options `--engine qwen36 --layers 40 --experts 256` avec vos valeurs réelles.
Le compilateur accepte 2 à 256 couches, 1 à 1 024 experts et un budget de 1 à
4 experts par couche. Le budget compte des identifiants, pas des octets. La
table en mémoire occupe au plus environ 3 Mio. L'entraînement Python nécessite
de la mémoire supplémentaire et accepte jusqu'à un million de transitions.
Il faut au moins cinq transitions entre appels consécutifs de couches voisines.

MycNA reçoit la couche et les deux octets de l'identifiant source. Sa sortie
classe jusqu'aux 256 experts cibles les plus fréquents de chaque couche sur
l'échantillon d'apprentissage. Chaque expert choisi à la couche suivante fournit
un exemple. La table n'utilise aucun score futur pendant la génération.

Le format texte commence par `NESM1 moteur couches experts budget lignes`.
Chaque ligne suivante contient `couche source nombre cible...`, en base zéro.
Un plan illisible, mal formé ou de dimensions incompatibles est désactivé avec
un avertissement. Deux modèles différents peuvent partager ces dimensions.
Créez un plan par version de modèle et gardez les traces, plans et historiques
dans un répertoire privé. Les sélections d'experts peuvent révéler des motifs
d'utilisation. Aucun fichier MycNA privé n'est fourni dans cette branche.
