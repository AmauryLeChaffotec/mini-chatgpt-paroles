# Mini ChatGPT Paroles

Ce projet est un mini ChatGPT local pour generer des paroles originales a partir d'un theme.

Il reprend l'esprit de `nanochat` en version tres petite :

- `prepare.py` transforme un dossier local `jul` garde hors GitHub en donnees d'entrainement.
- `model.py` contient un petit GPT caractere par caractere.
- `train.py` entraine le modele sur tes paroles locales.
- `generator.py` charge le modele et genere un texte.
- `app.py` lance une API FastAPI et une interface web en localhost.

Le but est de produire des paroles nouvelles inspirees par ton corpus local, pas de recopier des chansons existantes. Le generateur supprime aussi les lignes trop proches du corpus source.

## 1. Preparer l'environnement

Depuis le dossier du projet :

```powershell
cd mini-chatgpt-paroles
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell bloque l'activation :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Preparer les paroles

Le projet cherche par defaut les fichiers `.md` dans un dossier local `jul`. Ce dossier est ignore par Git et n'est pas publie sur GitHub.

```text
jul
```

Lance :

```powershell
python prepare.py
```

Cela cree :

```text
data\processed\train.bin
data\processed\val.bin
data\processed\meta.json
data\processed\source_lines.json
```

## 3. Entrainer le modele

Pour un premier test rapide sur CPU :

```powershell
python train.py --device cpu --max-iters 300 --batch-size 16 --block-size 128 --n-layer 3 --n-head 4 --n-embd 128
```

Pour un meilleur resultat, laisse tourner plus longtemps :

```powershell
python train.py --device auto --max-iters 3000 --batch-size 32 --block-size 256 --n-layer 4 --n-head 4 --n-embd 160
```

Le modele est sauvegarde ici :

```text
checkpoints\latest\ckpt.pt
```

## 4. Lancer le Mini ChatGPT en localhost

Depuis `mini-chatgpt-paroles` :

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Puis ouvre :

[http://127.0.0.1:8000](http://127.0.0.1:8000)

## 5. Generer sans navigateur

```powershell
python generate.py "la nuit dans la ville"
```

Tu peux regler la generation :

```powershell
python generate.py "la famille et les amis" --max-new-chars 1800 --temperature 0.9 --top-k 50
```

## Structure

```text
mini-chatgpt-paroles
|-- app.py
|-- generate.py
|-- generator.py
|-- model.py
|-- prepare.py
|-- train.py
|-- requirements.txt
|-- jul
|   `-- *.md   # local seulement, ignore par Git
|-- static
|   |-- index.html
|   |-- styles.css
|   `-- app.js
|-- data
|   `-- processed
`-- checkpoints
    `-- latest
```

## Notes importantes

- Sans entrainement, l'interface passe en mode demo.
- Plus le modele entraine longtemps, plus les resultats deviennent coherents.
- Si ton ordinateur a une carte NVIDIA compatible CUDA, `--device auto` peut utiliser le GPU.
- Les fichiers generes dans `data\processed` et `checkpoints` ne sont pas suivis par Git.
