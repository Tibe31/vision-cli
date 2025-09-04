# Piattaforma di Addestramento per Visione Artificiale

## 1. Panoramica

Questa piattaforma fornisce un'infrastruttura robusta e standardizzata per l'intero ciclo di vita dei modelli di visione artificiale, dall'addestramento al deploy. È progettata per gestire quattro task principali: **Classificazione**, **Segmentazione**, **Object Detection** e **Anomaly Detection**.

L'architettura si basa su due componenti principali:
-   `ai-engine`: Un repository Git contenente tutta la logica di addestramento, gli script di utilità e gli orchestratori.
-   `ai-data`: Un repository gestito con **DVC (Data Version Control)**, che ospita i dataset, le configurazioni specifiche dei progetti e gli artefatti generati (modelli, log, output).

L'obiettivo finale è produrre modelli ottimizzati e pronti per l'inferenza, con una conversione automatica nel formato standard **ONNX**.

---

## 2. Prerequisiti

Prima di iniziare, assicurarsi che i seguenti strumenti siano installati e configurati:

-   **Git**: Per il controllo di versione del codice (`ai-engine`).
-   **Conda**: Per la gestione degli ambienti Python. È richiesto Anaconda o Miniconda.
-   **DVC**: Per il controllo di versione dei dati e dei modelli. Installare con `pip install dvc`.

---

## 3. Setup Iniziale

Per configurare l'ambiente di lavoro per la prima volta, seguire questi passaggi:

1.  **Clonare i repository**:
    ```bash
    # (Assumendo che entrambi i repository siano nella stessa cartella principale)
    git clone <url_repository_ai-engine>
    git clone <url_repository_ai-data>
    ```

2.  **Configurare DVC**:
    Posizionarsi nella cartella `ai-data` e collegare il remote storage (es. S3, GCS, etc.).
    ```bash
    cd ai-data
    dvc remote modify --local myremote url s3://your-bucket/path
    ```

3.  **Scaricare i Dati**:
    Sempre dalla cartella `ai-data`, scaricare i dati e i modelli tracciati da DVC.
    ```bash
    dvc pull
    ```

4.  **Creare gli Ambienti Conda**:
    La piattaforma utilizza ambienti specifici per ogni tipo di task. Assicurarsi che esistano gli ambienti definiti nei file `ml_pipeline.yaml` (es. `tf2`, `yolov5`, `anomalib_env`). Se non esistono, crearli usando i file di requisiti appropriati.
    ```bash
    # Esempio per creare l'ambiente per YOLOv5
    conda create --name yolov5 python=3.9
    conda activate yolov5
    pip install -r ai-engine/scripts/object_detection/requirements.txt
    ```

---

## 4. Struttura del Progetto

La piattaforma è organizzata per separare nettamente codice, dati e artefatti.

```
C:/AI_projects/
│
├───ai-engine/              # Repository Git con la logica
│   ├───scripts/
│   │   ├───bat/            # Script batch (.bat) per avviare i workflow
│   │   │   ├───run_training.bat
│   │   │   └───run_testing.bat
│   │   ├───classification/ # Logica specifica per la classificazione
│   │   ├───object_detection/ # Logica specifica per Object Detection (YOLOv5)
│   │   ├───... (segmentation, anomaly_detection)
│   │   ├───configure_paths.py # Script per aggiornare dinamicamente i path
│   │   └───parse_yaml.py      # Utility per leggere YAML e gestire la selezione interattiva
│   └───...
│
├───ai-data/                # Repository DVC con dati e artefatti
│   ├───.dvc/               # Cartella di configurazione di DVC
│   ├───data/               # INPUT: Dataset e file di configurazione per progetto
│   │   └───[COMMESSA]/
│   │       ├───ml_pipeline.yaml
│   │       └───[MODELLO]/
│   │           ├───config.yaml
│   │           └───dataset/
│   │               ├───train/
│   │               └───val/
│   └───artifacts/          # OUTPUT: Modelli addestrati, log, output dei test
│       └───[COMMESSA]/
│           └───[MODELLO]/
│               ├───models/
│               └───onnx_models/
│
└───ARTIFACT.bat            # ENTRYPOINT PRINCIPALE della piattaforma
```

---

## 5. Flusso di Lavoro

L'interazione con la piattaforma avviene principalmente tramite gli script nella cartella `ai-engine/scripts/bat/`.

### 5.1. Addestramento di un Modello

1.  **Avvio**: Eseguire `ai-engine/scripts/bat/run_training.bat`.
2.  **Selezione Commessa**: Lo script chiederà di inserire il numero della commessa (es. `1230`).
3.  **Selezione Modello**: Verrà presentato un **menu numerico interattivo** con tutti i modelli disponibili per quella commessa. Selezionare il modello desiderato inserendo il numero corrispondente.
4.  **Configurazione Automatica**: Lo script `configure_paths.py` viene eseguito in background per aggiornare automaticamente i percorsi del dataset nel file `config.yaml`, garantendo che puntino sempre alla cartella `dataset/` corretta.
5.  **Avvio Training**: Dopo una pausa di conferma, l'ambiente Conda corretto viene attivato e lo script di training specifico per il tipo di modello viene eseguito.
6.  **Output**: I modelli addestrati (`.pt`, `.ckpt`, etc.) e i log vengono salvati in `ai-data/artifacts/`. I modelli vengono anche convertiti automaticamente in formato **ONNX**.

### 5.2. Testing di un Modello

Il flusso di testing è analogo a quello di training.
1.  **Avvio**: Eseguire `ai-engine/scripts/bat/run_testing.bat`.
2.  **Selezione**: Selezionare interattivamente la **commessa** e il **modello**.
3.  **Esecuzione**: Lo script di test (`test.py`) del modello scelto viene eseguito. Anche in questo caso, la selezione del checkpoint (`.pt` o `.ckpt`) da usare per il test avviene tramite un **menu interattivo** se ne viene trovato più di uno.
4.  **Output**: I risultati del test vengono salvati nella cartella `output` all'interno degli artefatti del modello.

---

## 6. Gestione delle Configurazioni

### 6.1. `ml_pipeline.yaml`

Questo file, situato in `ai-data/data/[COMMESSA]/`, definisce i modelli (o step) per una data commessa.

-   **Esempio**:
    ```yaml
    models:
      - model: st1
        type: classification
        env: tf2
      - model: st3_yolo
        type: object_detection
        env: yolov5
    ```

### 6.2. `config.yaml` e Convenzione dei Percorsi

Questo file, situato in `ai-data/data/[COMMESSA]/[MODELLO]/`, contiene gli iperparametri specifici per un task. **Non è più necessario specificare i percorsi del dataset**, in quanto vengono gestiti automaticamente. Lo script si aspetta la seguente struttura di cartelle:

```
[MODELLO]/
├───config.yaml
└───dataset/
    ├───train/
    └───val/
```

Le chiavi dei percorsi vengono popolate dinamicamente da `configure_paths.py` in base al `model_type`:

-   **Classification & Segmentation**:
    -   `train_dir`: `train`
    -   `val_dir`: `val`
-   **Object Detection**:
    -   `train`: `train`
    -   `val`: `val`
-   **Anomaly Detection**:
    -   `path.train`: `train`
    -   `path.test`: `test`
    -   `path.abnormal`: `abnormal`

#### Caso Speciale: `auto_split` per Classificazione

Se un `config.yaml` di classificazione contiene la sezione `auto_split` impostata su `enabled: true`, la logica cambia:
-   Lo script si aspetta che la cartella `dataset/` contenga direttamente le sottocartelle per ogni classe (es. `dataset/classe_A/`, `dataset/classe_B/`).
-   Lo script `configure_paths.py` imposterà `auto_split.source_dir` e `auto_split.output_dir` per puntare rispettivamente a `.../dataset/` e `.../tmp_split/` (relativi alla root del progetto).
-   Lo script di training (`data_splitter.py`) eseguirà automaticamente la suddivisione in `train`, `val` e `test` all'interno della cartella `tmp_split`, che verrà creata al momento.