# Piattaforma di Intelligenza Artificiale

Questo repository funge da monorepo per la gestione centralizzata di progetti di Machine Learning. È progettato per garantire riproducibilità, manutenibilità e scalabilità, separando nettamente il codice sorgente dalla gestione dei dati e degli artefatti di training.

## Filosofia di Progettazione

La piattaforma si basa su due directory principali:

1.  `ai-engine`: Contiene tutto il codice riutilizzabile, gli script di training, i test e le utility. Questa è la "mente" della piattaforma.
2.  `ai-data`: Contiene i dataset, gli artefatti dei modelli (pesi, log, metriche) e le configurazioni delle pipeline. Questa è la "memoria" della piattaforma, gestita tramite **DVC (Data Version Control)** per tracciare file di grandi dimensioni senza appesantire il repository Git.

Questa separazione permette di lavorare sul codice (`ai-engine`) in modo indipendente dai dati specifici di un progetto (`ai-data`), favorendo la modularità e il riutilizzo.

---

## Struttura della Piattaforma

```
C:/AI_projects/
├── ai-data/
│   ├── .dvc/         # Metadati e cache di DVC
│   ├── artifacts/    # Artefatti di training (modelli, log, output)
│   ├── data/         # Dataset (immagini, csv, etc.), tracciati con DVC
│   └── templates/    # Template di configurazione per nuovi progetti
│
└── ai-engine/
    ├── scripts/      # Script di utility per la gestione del progetto
    └── anomaly_detection/
    └── classification/
    └── object_detection/
    └── segmentation/ # Codice specifico per ogni task di ML (train, test, export)
```

### `ai-engine`

Il cuore logico della piattaforma.
- **`scripts/`**: Collezione di script Python per automatizzare le operazioni comuni:
    - `create_project.py`: Inizializza la struttura di un nuovo progetto in `ai-data`.
    - `dvc_manager.py`: Utility per interagire con DVC.
    - `config_paths.py`: Gestisce i percorsi e le configurazioni globali.
- **`{task}_detection/`**: Directory specifiche per ogni tipologia di task di Machine Learning (es. `object_detection`). Ognuna contiene la logica per:
    - `train.py`: Avviare il training del modello.
    - `test.py`: Valutare le performance del modello.
    - `export.py`: Esportare il modello in un formato per l'inferenza (es. ONNX).

### `ai-data`

Il repository per tutto ciò che non è codice sorgente.
- **`data/`**: Contiene i dataset grezzi e processati. Ogni sottodirectory corrisponde a un progetto ed è tracciata da un file `.dvc` corrispondente, che funge da puntatore ai dati reali archiviati in una risorsa remota (es. S3, GCS, etc.).
- **`artifacts/`**: Qui vengono salvati tutti gli output generati durante il training (pesi del modello, file di log, grafici delle metriche, esempi di predizioni). La struttura rispecchia quella dei progetti in `data/`.
- **`templates/`**: Contiene i file di configurazione di base (`ml_pipeline.yaml`, `config.yaml`) per i diversi tipi di task, usati da `create_project.py` per inizializzare un nuovo progetto con una struttura standard.

---

## Flusso di Lavoro Tipico

### 1. Creazione di un Nuovo Progetto

Per creare un nuovo progetto, utilizzare lo script `create_project.py`.

```bash
python ai-engine/scripts/create_project.py --project-name "1984" --station-name "st1_example" --task-type "object_detection"
```

Questo comando creerà la struttura di directory necessaria in `ai-data/data/1984/st1_example` e `ai-data/artifacts/1984/st1_example`, e copierà i template di configurazione appropriati.

### 2. Aggiunta e Versionamento dei Dati

1.  Aggiungere i file del dataset nella directory del progetto appena creata (es. `ai-data/data/1984/st1_example/images`).
2.  Usare DVC per tracciare i dati. È consigliabile usare lo script wrapper `dvc_add_safe.py` per garantire consistenza.

```bash
# Esempio di utilizzo di DVC
cd ai-data
dvc add data/1984/st1_example
git add data/1984/st1_example.dvc
git commit -m "Add dataset for project 1984/st1_example"
dvc push
```

### 3. Configurazione della Pipeline

Modificare il file `ml_pipeline.yaml` all'interno della directory del progetto (es. `ai-data/data/1984/st1_example/ml_pipeline.yaml`) per specificare iperparametri, percorsi dei dati, e altre impostazioni di training.

### 4. Training del Modello

Avviare il training eseguendo lo script `train.py` corrispondente al task del progetto, passando il percorso alla configurazione della pipeline.

```bash
python ai-engine/object_detection/train.py --config "C:/AI_projects/ai-data/data/1984/st1_example/ml_pipeline.yaml"
```

Gli artefatti verranno salvati automaticamente nella directory `artifacts` corrispondente.

### 5. Valutazione ed Esportazione

Similmente al training, usare gli script `test.py` ed `export.py` per valutare il modello e convertirlo per l'inferenza.

---

## Note

- **Consistenza dei percorsi**: La piattaforma si affida a una struttura di percorsi coerente. Lo script `config_paths.py` è il punto di riferimento per la risoluzione dei percorsi radice (`ai-engine`, `ai-data`).
- **Ambienti Virtuali**: È imperativo utilizzare un ambiente virtuale Python (`venv`, `conda`) per gestire le dipendenze di `ai-engine`. Le dipendenze possono variare tra i diversi task (es. `object_detection` vs `segmentation`).
- **Specificità di Windows**: La presenza di file `.bat` indica un'integrazione con script di shell Windows. Per un'operatività cross-platform, considerare la migrazione a script Python o a un task runner come `make`.
- **Submodule Git**: Il codice in `ai-engine/object_detection` sembra una versione modificata di un framework esistente (es. YOLOv5). Valutare l'uso di `git submodule` per gestire questa dipendenza in modo più pulito.
