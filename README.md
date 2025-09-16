# ARTIFACT – Imago Deep Learning Platform

**ARTIFACT** è una piattaforma modulare per la gestione di progetti di Machine Learning, sviluppata per garantire **riproducibilità**, **scalabilità** e **semplicità d’uso**.  

Il sistema fornisce un’interfaccia unica (script `.bat` su Windows, estendibile a script Python per cross-platform) che consente di gestire l’intero ciclo di vita di un progetto ML:  
- Creazione del progetto  
- Preparazione ed etichettatura dei dati  
- Versionamento con DVC  
- Training, test ed esportazione dei modelli  

---

## Filosofia

- Separazione tra **codice** (`ai-engine`) e **dati/artefatti** (`ai-data`)  
- Automazione delle operazioni più comuni tramite interfaccia testuale  
- Tracciabilità completa dei dataset e dei modelli tramite **DVC**  
- Supporto a più task di computer vision (classification, object detection, segmentation, anomaly detection)  

---

## Algoritmi Supportati

La piattaforma permette di addestrare **4 tipologie di algoritmi di visione artificiale**:

1. **Classification** – riconoscimento e categorizzazione di immagini.  
2. **Object Detection** – individuazione e localizzazione di oggetti tramite bounding box.  
3. **Segmentation** – segmentazione semantica/pixel-wise delle immagini.  
4. **Anomaly Detection** – rilevamento di anomalie o difetti visivi.  

---

## Struttura della Piattaforma

C:/AI_projects/
├── ai-data/
│ ├── .dvc/ # Metadati e cache DVC
│ ├── artifacts/ # Artefatti (modelli, log, output dei training)
│ ├── data/ # Dataset grezzi e processati, tracciati con DVC
│ └── templates/ # Template di configurazione per nuovi progetti
│
└── ai-engine/
├── scripts/ # Script di utility (creazione progetto, gestione DVC, config paths)
├── anomaly_detection/
├── classification/
├── object_detection/
└── segmentation/ # Codice di training, test ed export per i diversi task


### Funzionalità disponibili:
1. **Train**  
   Avvia il training del modello per il progetto corrente.  
   
2. **Test**  
   Esegue la validazione e genera le metriche di valutazione.  

3. **Crea Nuovo Progetto**  
   - Chiede i parametri principali: commessa, nome modello, tipo di task (classification, object detection, segmentation, anomaly detection).  
   - Inizializza la struttura cartelle in `ai-data`.  
   - Registra automaticamente il progetto in **DVC**.  

4. **Salva Modifiche Dati (DVC)**  
   - Attiva l’ambiente DVC.  
   - Permette di aggiungere nuovi dati, versionarli e pusharli seguendo i messaggi riportati.

5. **Etichetta Dati (Labeling)**  
   - Permette la scelta tra labeling per object detection e segmentation. 
   - Una volta effettuata la scelta apre i tools creati per permettere lo specifico labeling selezionato.

---

## Flusso di Lavoro

1. **Creazione nuovo progetto**  
   Dal menu → opzione 3 → si genera la struttura di cartelle per dataset e artefatti.  

2. **Preparazione dati**  
   - Copiare dataset nella cartella creata in `ai-data/data/`.  
   - Etichettare con opzione 5 (Labeling).  

3. **Versionamento dati**  
   Usare l’opzione 4 per salvare dataset e artefatti su DVC e sincronizzarli con Git.  

4. **Configurazione pipeline**  
   Ogni progetto ha un file `ml_pipeline.yaml` per iperparametri, dataset path, configurazioni di training.  

5. **Training e test**  
   Dal menu, usare le opzioni 1 (Train) e 2 (Test).  

---

## Gestione degli Ambienti

La piattaforma utilizza **ambienti Conda dedicati** per isolare le dipendenze in base al tipo di operazione da eseguire.  

Gli ambienti vengono attivati **automaticamente** dagli script `.bat`:  
- **dvc** → usato per tutte le operazioni di versionamento dei dati.  
- **labelimg** → usato per l’etichettatura delle immagini.  
- **altri ambienti** possono essere definiti per task di training (es. PyTorch, TensorFlow).  

L’utente non deve attivare o disattivare manualmente gli ambienti: il sistema si occupa di tutto.  

---
