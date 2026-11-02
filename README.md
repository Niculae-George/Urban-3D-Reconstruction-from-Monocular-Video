# Reconstrucția geometrică a scenelor urbane din video monocular

**Proiect de licență · Viziune artificială · Reconstrucție 3D · Realitate virtuală**

Proiectul propune transformarea unui video RGB înregistrat cu o singură cameră într-o reprezentare geometrică tridimensională a unei scene urbane. Rezultatul urmărit este o scenă urbană simplificată: suprafețe de drum, fațade plane și, unde observațiile permit, volume simple ale clădirilor. Mesh-ul fără texturi este destinat explorării în realitate virtuală.

**Stadiu:** demonstrație de segmentare SegFormer-B0 preantrenat și diagnostic geometric sintetic. Reconstrucția completă din video și demonstrația VR reprezintă rezultate urmărite, încă nevalidate în proiect.

## Motivație și obiectiv

Reconstrucția din video monocular oferă perspectiva utilizării unei surse vizuale accesibile pentru reprezentarea spațiului real. Dificultatea centrală este recuperarea unei geometrii coerente din proiecții bidimensionale, în prezența ocluziilor, a ambiguității scării și a erorilor de percepție.

Lucrarea urmărește forma generală și organizarea spațială a drumului și clădirilor. Ferestrele, balcoanele, ornamentele și texturile nu fac parte din rezultatul de bază. Precizia contururilor și integrarea observațiilor susțin această geometrie simplificată. Rezultatul final propus este un mesh fără texturi sau culori, explorabil în Unreal Engine prin VR. Procesarea este concepută local și offline, pe scene predominant statice.

## Referință vizuală

![Referință vizuală: scenă urbană cu geometrie simplificată, fără texturi](assets/urban-geometry-reference.png)

*Imagine furnizată ca referință pentru rezultatul dorit; nu reprezintă un rezultat generat de proiect. Prototipul urmărește clădiri chiar mai simple, fără ferestre sau ornamente. Acoperirea geometrică depinde de suprafețele observate; imaginea nu implică recuperarea unui oraș complet dintr-un cadru.*

## Abordare în două etape

Primul prototip geometric folosește **un singur cadru RGB**, calibrarea camerei și modele preantrenate de segmentare și depth. Punctele valide sunt aproximate prin plane, din care rezultă un mesh parțial al drumului și fațadelor vizibile. În această etapă nu este necesară estimarea mișcării camerei.

```mermaid
flowchart TD
    I["Cadru RGB + calibrare K"] --> S["Segmentare semantică<br/>Drum · clădire · persoană · rest"]
    I --> D["Estimare depth preantrenată"]
    S --> F["Selecția pixelilor de drum și clădire<br/>Filtrarea observațiilor nefiabile"]
    D --> F
    I -->|K| P["Puncte 3D în reperul camerei"]
    F --> P
    P --> G["Aproximare prin plane<br/>Drum și fațade"]
    G --> M["Mesh simplificat, parțial"]
```

Extinderea la video folosește **cadre-cheie cu suprapunere suficientă**, fără obligația procesării fiecărui cadru. Rotația și translația aliniază observațiile; adâncimile și translațiile trebuie exprimate într-o scară compatibilă.

```mermaid
flowchart TD
    V["Video RGB + calibrare"] --> C["Selectare cadre-cheie"]
    C --> O["Segmentare + depth per cadru"]
    C --> T["Estimarea camerelor<br/>Rotație și translație"]
    O --> A["Alinierea scării și transformarea<br/>punctelor într-un reper comun"]
    T --> A
    A --> F["Filtrare și fuziune între vederi"]
    F --> G["Plane și geometrie urbană simplificată"]
    G --> M["Mesh fără texturi"]
    M --> R["Explorare VR în Unreal Engine"]
```

Simplificarea reduce complexitatea suprafețelor finale, dar nu elimină problema alinierii între cadre. Un model de depth oferă geometrie relativă la fiecare cameră, fără a determina singur poziția camerelor într-o scenă comună.

Prima implementare folosește SegFormer-B0 preantrenat pe ADE20K, cu regruparea predicțiilor în patru clase. Fine-tuning-ul pe Mapillary Vistas rămâne primul obiectiv de învățare. Depth-ul preantrenat, aproximarea prin plane și integrarea video sunt etape propuse, încă nevalidate pe imagini reale în proiect.

## Problema geometrică: orientare vizuală pe teren în pantă

**Sistemul trebuie să funcționeze exclusiv din imagini RGB, fără giroscop sau IMU.** Mișcarea camerei și orientarea scenei sunt estimate vizual. Calibrarea intrinsecă K descrie proiecția camerei; nu furnizează verticala sau orientarea față de gravitație.

Pe străzile în pantă, camera poate urca sau coborî urmărind drumul. Verticala imaginii diferă astfel de verticala lumii. Reconstrucția trebuie să distingă rotația camerei de geometria terenului pentru a evita clădiri înclinate artificial și străzi deformate.

Abordarea teoretică propusă cuprinde:

1. **Mișcare vizuală:** estimarea rotației și translației între cadre din corespondențe pe geometria statică.
2. **Reper comun:** integrarea observațiilor într-o scară compatibilă, păstrând variațiile de înălțime ale drumului.
3. **Verticală comună:** estimarea din muchii arhitecturale și direcții dominante, agregate între mai multe cadre în același reper.
4. **Simplificare:** păstrarea pantelor și construirea clădirilor pe verticala comună estimată, sub ipoteza că majoritatea clădirilor sunt verticale.

Pentru transformarea cameră → lume:

```math
\mathbf{p}_{\mathrm{lume}} = R_t\,\mathbf{p}_{\mathrm{cameră}} + \mathbf{t}_t
```

În reperul XYZ, Z reprezintă verticala estimată. Definirea axelor nu recuperează transformările camerelor și nu rezolvă ambiguitatea scării.

**Cerință de design: verticala imaginii, normala drumului și verticala scenei sunt tratate separat.** Drumul poate fi înclinat, camera poate avea propria rotație, iar clădirile pot rămâne verticale. Nu este impusă orizontalitatea drumului; structurile realmente înclinate nu sunt îndreptate automat.

Orientarea absolută față de gravitație nu poate fi garantată numai din imagini, fără ipoteze despre scenă. Verticalitatea dominantă a clădirilor este o ipoteză structurală explicită. **Propunerea nu este validată experimental:** lipsa reperelor arhitecturale, driftul camerelor și erorile de depth sau scară pot compromite orientarea și geometria reconstrucției.

## Primul obiectiv: segmentare și contururi precise

Prima etapă se concentrează pe un model care identifică **drumul, clădirile, persoanele și restul scenei**, cu prioritate pentru frontierele vizibile ale regiunilor. Reprezentarea inițială include măști semantice, probabilități pe clase și contururi extrase din predicții.

Frontierele semantice sunt distincte de muchiile geometrice și de variațiile de textură. Un colț între două fațade poate aparține aceleiași clase, în timp ce o umbră sau textura unei ferestre poate produce o margine vizuală fără schimbarea suprafeței. Această distincție definește interpretarea primului obiectiv. Masca semantică nu separă obligatoriu două clădiri alăturate; delimitarea unor clădiri individuale necesită indicii geometrice suplimentare și nu este garantată.

## Demonstrația de segmentare

Prima implementare procesează o imagine RGB folosind [SegFormer-B0 preantrenat pe ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512). Nu necesită Mapillary Vistas. Probabilitățile celor 150 de clase sursă sunt însumate în cele patru clase ale proiectului înaintea alegerii etichetei finale.

| ID | Clasă | Etichete ADE20K incluse |
|---|---|---|
| 0 | Rest | Celelalte etichete, inclusiv trotuare, ziduri și vehicule |
| 1 | Drum | `road` |
| 2 | Clădire | `building`, `house`, `skyscraper`, `hovel` |
| 3 | Persoană | `person` |

Intrarea modelului este redimensionată la 512 × 512. Scorurile sunt interpolate la rezoluția imaginii originale înainte de clasificare. Orientarea EXIF este aplicată la încărcare. Rezoluția originală a exportului nu înseamnă recuperarea detaliilor pierdute la redimensionare.

Mediul Python 3.12 și dependențele sunt descrise în `pyproject.toml` și fixate în `uv.lock`:

```bash
uv sync --python 3.12
uv run python scripts/segment_image.py /cale/imagine.jpg --output outputs/exemplu
uv run python -m unittest discover -s tests -v
```

Checkpointul este păstrat în `models/pretrained/segformer-b0-ade20k/`, locație definită prin constanta `MODEL_DIR` din script și exclusă din Git. Dacă directorul lipsește, prima inferență descarcă modelul și salvează local ponderile și configurația. Rulările următoare încarcă exclusiv fișierele locale, fără acces la Hugging Face. Cache-ul intermediar al descărcării rămâne în `.cache/huggingface/`.

Selecția automată folosește CUDA, apoi MPS pe Apple Silicon, apoi CPU; `--device cpu` permite alegerea explicită a CPU-ului. Directorul de rezultate trebuie să fie nou sau gol, pentru a evita suprascrierea exporturilor.

| Export | Conținut |
|---|---|
| `mask.png` | Etichete 0–3 la rezoluția imaginii orientate |
| `mask_color.png` | Culori de diagnostic pentru cele patru clase |
| `overlay.png` | Imagine cu mască suprapusă și contururi galbene |
| `contours.png` | Tranziții între clase, marcate pe ambele laturi, cu vecinătate de patru pixeli |
| `person_mask.png` | Persoane prezise, alb pe fundal negru |
| `probabilities.npz` | Probabilități grupate, axe `(clasă, înălțime, lățime)` |
| `report.json` | Checkpoint, versiunea sa, dispozitiv, clase și numărul de pixeli |

Aceasta este o demonstrație de inferență, fără antrenare pe Mapillary și fără evaluare cantitativă a preciziei. Probabilitățile nu reprezintă încredere calibrată. Contururile includ limitele ocluziilor; silueta unei persoane în fața unei clădiri nu constituie o muchie fizică a clădirii. Masca persoanelor nu elimină toate obiectele mobile, iar suprafețele ascunse rămân necunoscute.

## Dataset ales: Mapillary Vistas

**[Mapillary Vistas](https://www.mapillary.com/dataset/vistas)** este datasetul ales pentru fine-tuning-ul primului model de segmentare semantică și evaluarea contururilor. Diversitatea scenelor urbane, a regiunilor geografice și a camerelor motivează această alegere pentru imagini obținute în condiții variate.

Configurația experimentală propusă folosește imaginile și măștile din **train** pentru antrenare și **validation** pentru evaluarea intermediară și selecția configurației. Un subset de train permite verificarea inițială a fluxului înaintea utilizării întregului set de antrenare. Separarea oficială a datelor este păstrată.

Etichetele sunt regrupate în **drum / clădire / persoană / rest**. Pixelii marcați `ignore` rămân excluși din funcția de pierdere și din metrici. Maparea exactă va fi stabilită din taxonomia ediției descărcate; tabelul ADE20K din demonstrația de inferență descrie exclusiv checkpointul curent.

Contururile sunt extrase din măștile semantice și evaluate separat față de frontierele măștilor de referință, cu tratarea explicită a regiunilor `ignore`. Precizia lor rămâne un rezultat de măsurat experimental.

| Dataset | Rol în proiect |
|---|---|
| Mapillary Vistas | Dataset principal ales pentru fine-tuning și evaluarea segmentării și contururilor |
| ADE20K | Sursa preantrenării checkpointului SegFormer-B0 utilizat în demonstrația curentă |
| [Cityscapes Fine](https://www.cityscapes-dataset.com/dataset-overview/) | Rezervat evaluării separate a generalizării, cu maparea etichetelor și proveniența checkpointului declarate |
| [Mapillary Street-level Sequences (MSLS)](https://github.com/mapillary/mapillary_sls) | Sursă complementară pentru explorarea secvențelor și recunoașterea locurilor; nu înlocuiește măștile semantice Vistas |
| [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) | Candidat pentru analiza camerelor și evaluarea reconstrucției geometrice |

Prezența unei arhive în `data/downloads/` nu confirmă disponibilitatea unui dataset utilizabil; integritatea și structura datelor necesită validare separată. Condițiile de acces, licența și taxonomia ediției vor fi verificate înaintea utilizării. Demonstrația curentă folosește ponderile preantrenate pe ADE20K și poate procesa imagini proprii fără descărcarea dataseturilor.

## Evaluarea propusă

| Dimensiune | Indicatori și perspectivă |
|---|---|
| Segmentare | IoU per clasă; mIoU pentru cele patru clase |
| Contururi | Precision, recall și F1 per clasă, cu rezoluție și toleranță spațială declarate |
| Stabilitate temporală | Analiza variației predicțiilor pe secvențe separate |
| Geometrie pe un cadru | Eroarea aproximării prin plane, reproiecția contururilor și păstrarea discontinuităților; evaluare 3D unde există referințe |
| Reconstrucție din secvențe | Precizie și acoperire geometrică, consistență între vederi și analiza explicită a scării |
| Explorare VR | Inspecția mesh-ului importat și a coerenței spațiale percepute |

Separarea datelor pe scene sau secvențe independente susține evaluarea generalizării. Configurațiile sunt selectate pe validation, iar datele rezervate evaluării finale rămân distincte. Proiectul nu raportează încă scoruri experimentale pentru aceste obiective.

## Lucrări înrudite

### TRISTAR: percepție monoculară pentru navigație

[Citește paperul TRISTAR — Google Drive](https://drive.google.com/file/d/1MXxOTgggA8TboaoaHpeuxqS4MqlcM-cX/view)

O lucrare înrudită este **TRISTAR: Triple-Signal Stair Recognition and Vision-Only Indoor Navigation for Search-and-Rescue Micro-UAVs**, de **Octavian Gîngu și Stelian Spînu**. Manuscrisul furnizat prezintă navigație indoor bazată pe video monocular, cu detecția ușilor și recunoașterea scărilor pentru controlul unei drone.

Metoda combină adâncimea estimată prin **Depth Anything V2** cu indicii structurale **Sobel** și texturale **Gabor**. Similaritatea cu proiectul constă în utilizarea informației RGB monoculare, a adâncimii estimate și a procesării geometrice pentru interpretarea scenei.

| Aspect | TRISTAR | Proiectul de licență propus |
|---|---|---|
| Mediu | Interior: uși, coridoare și scări | Exterior urban: drum și clădiri |
| Obiectiv | Percepție pentru navigație și control | Reconstrucție geometrică și explorare VR |
| Indicii vizuale | Sobel, Gabor și depth pentru recunoașterea scărilor | Segmentare semantică și contururi, depth și estimarea camerelor |
| Modele neuronale | Modele preantrenate integrate în sistem | SegFormer-B0 preantrenat pentru prima demonstrație; fine-tuning semantic planificat |
| Reprezentare globală | Manuscrisul precizează absența unei hărți SLAM globale | Puncte 3D integrate și mesh într-un reper comun |

Lucrarea oferă o referință metodologică pentru combinarea indiciilor complementare, studiile de ablație și analiza eșecurilor. Contribuția sa este apropiată de partea de percepție monoculară, fără a demonstra segmentarea drumului și clădirilor sau reconstrucția unui mesh. Metricile de detecție raportate în TRISTAR nu sunt direct comparabile cu precizia frontierelor semantice urmărită aici.

**Referință:** O. Gîngu și S. Spînu, *TRISTAR: Triple-Signal Stair Recognition and Vision-Only Indoor Navigation for Search-and-Rescue Micro-UAVs*, manuscris furnizat pentru analiză, 2026. [Documentul indicat](https://drive.google.com/file/d/1MXxOTgggA8TboaoaHpeuxqS4MqlcM-cX/view). Descrierea se bazează pe cele cinci pagini furnizate; statutul editorial și rezultatele nu au fost verificate independent.

#### Elemente utilizabile din TRISTAR

Adaptările de mai jos reprezintă direcții experimentale ale proiectului; eficiența lor pe scene urbane rămâne de evaluat.

| Element din lucrare | Utilizare posibilă în proiect | Beneficiu și condiții |
|---|---|---|
| Indicii complementare: RGB, Sobel și depth | Compararea frontierelor semantice cu gradientul imaginii și discontinuitățile de adâncime | Poate evidenția contururi deplasate sau suprafețe amestecate. Sobel detectează și texturi/umbre, iar frontierele semantice nu coincid obligatoriu cu salturi de depth |
| Depth Anything V2 integrat ca model preantrenat | Candidat preantrenat pentru prototipul geometric și reper pentru compararea estimatoarelor de depth | Permite compararea metodelor de estimare a adâncimii și nu garantează scară metrică |
| Calibrarea empirică a adâncimii | Analizarea erorii față de distanțe de referință disponibile în datele de evaluare | Ajută la cuantificarea erorilor de scară. Profilurile indoor ale autorilor nu se transferă automat la exterior și nu rezolvă alinierea între cadre |
| Medie mobilă exponențială și confirmare în cadre consecutive | Stabilizarea unor scoruri de încredere sau decizii de acceptare a observațiilor | Poate reduce fluctuațiile. Netezirea directă a măștilor ori a depth-ului necesită compensarea mișcării și tratarea ocluziilor |
| Studii de ablație și analiza eșecurilor | Compararea segmentării singure cu variante asistate de muchii/depth, în aceleași condiții | Arată dacă fiecare componentă îmbunătățește efectiv IoU și F1 pe contururi, inclusiv în umbre, reflexii și lumină slabă |

Pentru primul obiectiv, contribuția cea mai utilă este **validarea contururilor prin indicii complementare și ablații**. Filtrele Gabor sunt motivate în TRISTAR de textura repetitivă a scărilor; utilitatea lor pentru frontierele drumului și clădirilor nu este demonstrată de lucrare.

### 2D to 3D Vehicle Damage Segmentation in Gaussian Splatting

[Citește paperul despre segmentare 2D–3D în Gaussian Splatting — Google Drive](https://drive.google.com/file/d/1oZte9ImWg0Xv0ceRNVd70bny6MxjSy8U/view)

Lucrarea **2D to 3D Vehicle Damage Segmentation in Gaussian Splatting**, de **Dragoș-Andrei Chileban, Andrei-Ștefan Bulzan și Cosmin Cernăzanu-Glăvan**, prezintă transferul măștilor 2D de deteriorare a vehiculelor într-o reconstrucție **3D Gaussian Splatting (3D-GS)**. Parametrii camerelor sunt estimați prin **Structure from Motion, folosind COLMAP**, iar segmentarea 2D utilizează un model YOLO11 antrenat pe date de deteriorare auto.

Metoda proiectează primitivele gaussiene în imagine, selectează candidații corespunzători măștii și elimină contribuțiile de fundal printr-o strategie de tip **Z-buffering**, urmată de filtrare statistică după adâncime și opacitate. Etapa de transfer a măștii în 3D nu necesită antrenare suplimentară și poate utiliza o singură mască adnotată. **Reconstrucția 3D necesită însă mai multe imagini**; utilizarea unei singure măști nu înseamnă recuperarea întregii geometrii dintr-un singur cadru.

| Aspect | Lucrarea analizată | Relevanță pentru proiect |
|---|---|---|
| Legătura 2D–3D | Asocierea unei măști cu primitivele unei reconstrucții existente | Referință pentru transferul etichetelor drum/clădiri către geometria comună |
| Camere | Parametri estimați prin SfM/COLMAP | Exemplu de integrare a segmentării cu estimarea geometrică a camerelor |
| Ocluzii și zgomot | Z-buffering și filtrare după depth și opacitate | Principii utile pentru controlul vizibilității și eliminarea observațiilor nefiabile |
| Reprezentare | Primitive gaussiene cu proprietăți de randare | Proiectul urmărește o suprafață discretizată printr-un mesh fără texturi |
| Evaluare | Măști reproiectate în 2D și consistență între vederi | Evaluare complementară verificării preciziei geometrice 3D |

Lucrarea este relevantă în special pentru **asocierea segmentării 2D cu o reprezentare 3D și tratarea ocluziilor**. Ea nu validează direct contururile semantice urbane, estimarea depth per pixel sau generarea unui mesh pentru VR. Reprezentarea 3D-GS nu furnizează automat o suprafață cu topologie și coliziuni utilizabile ca mesh. Autorii menționează dependența de calitatea măștilor și a reconstrucției, dificultățile suprafețelor reflectante și transparente și limitele segmentării regiunilor insuficient vizibile din vederea adnotată.

**Referință:** D.-A. Chileban, A.-Ș. Bulzan și C. Cernăzanu-Glăvan, *2D to 3D Vehicle Damage Segmentation in Gaussian Splatting*, manuscris furnizat pentru analiză, 2026. [Documentul indicat](https://drive.google.com/file/d/1oZte9ImWg0Xv0ceRNVd70bny6MxjSy8U/view). Descrierea se bazează pe capturile paginilor 1–5 furnizate; statutul editorial și rezultatele nu au fost verificate independent.

#### Elemente utilizabile din lucrarea despre Gaussian Splatting

Principiile de proiecție și vizibilitate pot inspira etapa geometrică fără adoptarea reprezentării 3D-GS. Aplicarea lor la puncte sau mesh constituie o adaptare propusă aici.

| Element din lucrare | Utilizare posibilă în proiect | Beneficiu și condiții |
|---|---|---|
| Estimarea camerelor prin SfM/COLMAP | Reper pentru recuperarea rotației, translației și structurii din cadre selectate | Oferă baza alinierii geometrice; presupune suprapunere și corespondențe suficiente între imagini, iar scara monoculară necesită tratare separată |
| Asocierea măștii 2D cu geometria 3D | Proiectarea punctelor 3D în cadre și preluarea etichetelor drum/clădiri de la pixelii vizibili | Permite construirea unei geometrii cu etichete semantice și inspectarea asocierilor greșite; masca singură nu determină adâncimea |
| Selecție în funcție de vizibilitate, de tip Z-buffer | Compararea adâncimii unui punct proiectat cu suprafața vizibilă în cadrul respectiv | Reduce atribuirea etichetei unui obiect din prim-plan către geometria din spatele său; toleranța trebuie adaptată erorilor de depth și cameră |
| Filtrarea observațiilor nefiabile | Analizarea punctelor izolate și a inconsistențelor de adâncime înainte de fuziune | Poate reduce artefactele mesh-ului. Opacitatea este specifică 3D-GS, iar filtrarea globală după medie și deviație standard poate elimina suprafețe urbane valide aflate la distanțe diferite |
| Evaluare prin reproiecție în alte vederi | Reproiectarea geometriei etichetate în cadre rezervate evaluării și compararea cu măști de referință | Verifică păstrarea contururilor și consistența între vederi; completează evaluarea 3D, fără a demonstra singură precizia geometrică |

Contribuția cea mai apropiată de obiectivul final este **legătura dintre segmentarea 2D, camere și geometria vizibilă în 3D**. Pentru mesh-ul destinat VR, generarea suprafețelor, topologia și coliziunile rămân etape separate. Reconstrucția Gaussian Splatting și detectorul de deteriorări auto nu sunt necesare pentru preluarea acestor principii.

## Stadiul proiectului

| Componentă | Stare |
|---|---|
| Prezentarea abordării și diagrame Mermaid | Documentate |
| Diagnostic geometric sintetic | Generator de scene GLB și rapoarte glTF existente |
| Date pentru antrenare | Mapillary Vistas ales; utilizarea datelor depinde de validarea arhivei și etichetelor |
| Segmentare și contururi | CLI pentru inferență preantrenată și export; fără fine-tuning sau scoruri validate pe date reale |
| Geometrie dintr-un cadru real | Depth preantrenat, plane și mesh parțial: componente propuse, fără integrare validată |
| Camere și fuziune între cadre-cheie | Extensie ulterioară, fără integrare validată |
| Mesh din video real și demonstrație VR | Rezultate urmărite |

Diagnosticul sintetic explorează reproiecția din depth, mascarea și separarea suprafețelor. El nu reprezintă antrenare ML sau validarea reconstrucției din video real. Culorile sale de diagnostic sunt distincte de reprezentarea finală propusă, fără culori sau texturi.

## Limite ale abordării

Scara metrică nu este garantată de observațiile monoculare. Erorile de adâncime și de estimare a camerelor se pot acumula, iar reflexiile, lipsa texturii și obiectele în mișcare reduc fiabilitatea reconstrucției.

Un singur cadru oferă o reprezentare parțială, dependentă de estimarea depth. Acoperișurile nevăzute, spatele clădirilor și grosimea lor nu pot fi recuperate fidel doar din contururi. Aspectul unei machete urbane este ținta vizuală; el nu implică recuperarea unui oraș complet dintr-o vedere stradală.

Aproximarea drumului printr-un plan este locală; pantele și schimbările de nivel pot necesita mai multe plane. Constrângerile de verticalitate ale fațadelor necesită o estimare justificată a orientării.

Suprafețele ascunse rămân necunoscute în absența altor observații. Eventualele completări geometrice locale au statut de ipoteză, distinct de geometria observată. Un obstacol observat nu devine spațiu liber prin extrapolarea suprafeței de sub el.

Scopul de bază se concentrează pe reconstrucție și evaluare, fără segmentare pe instanțe, editare de obiecte, generare neuronală sau procesare în timp real.

## Resurse disponibile

| Resursă | Conținut |
|---|---|
| [Inferență SegFormer](scripts/segment_image.py) | Segmentare în patru clase și exportul contururilor |
| [Verificări automate](tests/test_segmentation.py) | Maparea etichetelor, agregarea probabilităților și exporturile |
| [Generator de diagnostic](scripts/generate_diagnostic_mesh.py) | Geometrie sintetică derivată din depth |

Datele, documentele de lucru, checkpointurile, mediul Python și rezultatele generate sunt păstrate local, în directoare excluse din Git. Generatorul geometric exportă implicit în `outputs/diagnostic/`.
