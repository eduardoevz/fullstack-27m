<div align="center">

<img src="docs/nexora_banner.svg" alt="Nexora — fullstack-27m v2 Full-Stack Code LLM Built 100% From Scratch on CPU" width="100%" />

<br/>

[![Release](https://img.shields.io/badge/release-v2.0.0-38BDF8?style=flat-square)](https://github.com/eduardoevz/fullstack-27m/releases/tag/v2.0.0)
[![Parameters](https://img.shields.io/badge/parameters-20.45M-0D131F?style=flat-square)](config/nexora_release.json)
[![Training](https://img.shields.io/badge/tokens-~1.1B_CPU_FP32-1E293B?style=flat-square)](avance/fase-11-entrenamiento-fim.md)
[![Syntax](https://img.shields.io/badge/syntax_512tok-72%25-22C55E?style=flat-square)](benchmarks/v2_final_syntax512_rep1.1.json)
[![Speed](https://img.shields.io/badge/CPU_inference-104_tok%2Fs-0EA5E9?style=flat-square)](avance/fase-13-inferencia-producto.md)
[![Tests](https://img.shields.io/badge/pytest-356_passing-16A34A?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/license-MIT-475569?style=flat-square)](LICENSE)

**Modelo de lenguaje causal de código Full Stack (`20.45 M` parámetros) con autocompletado, relleno en el cursor (*Fill-in-the-Middle*, FIM) e interfaz web local cero dependencias (**Nexora**) — diseñado, medido y entrenado 100 % desde cero en la CPU de un portátil sin GPU.**

[Nexora en Acción](#-nexora-interfaz-web-local-cero-dependencias) · [Arquitectura](#-arquitectura-y-decisiones-medidas-en-cpu) · [Resultados v1 vs v2](#-resultados-medidos-sin-adornos) · [Arranque en 2 Minutos](#-arranque-rápido-en-cualquier-máquina-sin-reentrenar) · [Limitaciones Honestas](#-qué-hace-bien-qué-no-y-limitaciones-reales) · [Bitácora de Fases](#-estructura-y-bitácora-de-fases-0014)

</div>

---

## ¿Qué es Nexora / `fullstack-27m`?

**`fullstack-27m` v2** (servido en su interfaz web local **Nexora**) es un LLM especialista en código Full Stack — **React, Next.js, TypeScript, JavaScript, Node (Express, NestJS) y Python (FastAPI, Flask)** — construido de principio a fin bajo una restricción radical: **cero GPU y 100 % desde pesos aleatorios en un portátil Intel Core i5-1135G7 (4 núcleos, 16 GB RAM)**.

- **Arquitectura moderna estilo Llama:** `20,454,912` parámetros (`L=8, d=384, H=6, d_ff=1024, T=512`), **RoPE**, **RMSNorm**, **SwiGLU**, **embeddings atados**, `bias=False` y **caché KV (`9×` aceleración)**.
- **Tokenizador BPE propio orientado a código:** `16,387` tokens (incluidos 3 marcadores FIM: `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`), elegido midiendo compresión vs. velocidad real.
- **`~1,100 millones` de tokens entrenados en CPU FP32:** `15,260` pasos en v1 (`500M` tok, pérdida `1.477`) + `18,310` pasos en v2 con formato **FIM** (`~600M` tok adicionales, pérdida `1.360` en `tokens_v2`).
- **Evaluación dura con parsers reales:** `ast.parse` y `pyflakes` para Python, compilador **TypeScript 5.x** para JS/JSX/TS/TSX, 200 casos FIM, suite de 20 prompts del dominio y 30 tareas funcionales (`pass@1`).
- **Nexora (IDE web local cero dependencias):** servidor SSE escrito con la biblioteca estándar `http.server` de Python y una sola página HTML/CSS/JS puro con resaltador sintáctico propio, **Completar (`Ctrl+Enter`)** y **Rellenar en el cursor (`Alt+Enter`)**.

---

## Nexora: Interfaz Web Local (Cero Dependencias)

<div align="center">
  <img src="samples/nexora-demo.gif" alt="Nexora completando y rellenando código en el cursor en tiempo real" width="100%" />
</div>

> *Grabación real cuadro a cuadro a velocidad real del servidor local (una sola generación por caso, sin selección): observa cómo el relleno de `sumar` se resuelve a medias y añade una llave de más — transparencia fiel de lo que hace un modelo de `20.45 M` parámetros ([captura de la ficha del modelo](samples/nexora-ficha.jpg)).*

- **Completar (`Ctrl+Enter`):** continúa código desde el final en tiempo real vía SSE, vetando automáticamente marcadores FIM (`banned_ids`).
- **Rellenar en el cursor (`Alt+Enter`):** inserta `<CURSOR>` donde esté el cursor y genera solo el bloque faltante resaltado en color distinto.
- **Controles en vivo:** selector de lenguaje (`js`, `jsx`, `ts`, `tsx`, `py`), temperatura, tokens máximos, penalización de repetición, telemetría `tok/s`, botón **Detener** con aborto limpio y pestaña **Ficha del modelo** con cifras reales.

---

## Arquitectura y Decisiones Medidas en CPU

```mermaid
flowchart LR
    User["Desarrollador<br/>Navegador / CLI"] --> UI["Nexora Web IDE<br/>HTML · CSS · JS puro (0 deps)"]
    User --> CLI["CLI Interactiva<br/>demo_v2.bat · src/cli.py"]
    UI -->|"HTTP / SSE (127.0.0.1:8765)"| Srv["http.server Local<br/>Lock 429 · Aborto limpio · Path-safe"]
    CLI --> Gen
    Srv --> Gen["Generador Autoregresivo (src/sample.py)<br/>KV-Cache 9x · Sliding RoPE · rep=1.1 · min_p · banned_ids"]
    Gen --> Model["GPT Llama-style (20.45M)<br/>8L · d=384 · 6H · SwiGLU · RMSNorm · RoPE · Tied Emb"]
    Model <--> Tok["BPE Código Propio<br/>16,387 tokens · <|file|> <|lang_x|> <|fim_*|>"]
```

Cada decisión arquitectónica del repositorio se tomó **midiendo en el Intel i5-1135G7 real antes de entrenar**:

| Decisión de Ingeniería | Experimento / Medición Real en i5-1135G7 | Resultado Adoptado |
| :--- | :--- | :--- |
| **¿`27M` o `50M` parámetros?** | `48.3M` (`303 tok/s`) habría tardado `~45 días` para Chinchilla; `d=384, L=8` alcanzó `1,057 tok/s` (`~19 tok/param` en ~5–8 días). | **`d=384, L=8`** (`20.45M` tras vocab `16k`) |
| **¿`FP32` o `BF16`?** | GEMM `1024×1024` (4 hilos): `FP32 = 213.8 GFLOPS` vs `BF16 = 59.1 GFLOPS` (**`3.6×` más lento** por falta de `AVX512_BF16`). | **`FP32` puro** |
| **¿4 u 8 hilos (SMT)?** | `1h = 105.7` · `2h = 214.4` · **`4h = 349.8 GFLOPS`** · `8h = 228.2 GFLOPS` (`-35 %` por contención vectorial). | **`num_threads = 4`** |
| **¿Vocabulario `16k` o `32k`?** | `16,384` logra `96.7 %` de la compresión de `32,768` eliminando casi la mitad del coste del `lm_head`. | **`16,384` + `3` tokens FIM (`16,387`)** |
| **¿Cuantización dinámica `INT8`?** | PyTorch CPU `onednn`: `INT8 = 84 tok/s` (`76` dejando `lm_head` en FP32) vs **`FP32 = 104 tok/s`** (`0.80×`). | **Descartada (`FP32` es más rápido)** |
| **Fuga de marcadores FIM (Fase 11)** | En generación normal aparecían `<\|fim_suffix\|>` en `19–46 %` de muestras; vetarlos (`banned_ids`) elevó la sintaxis estricta de `36 % → 44 %`. | **Veto FIM automático sin `<CURSOR>`** |

---

## Resultados Medidos (Sin Adornos)

### 1. Comparativa `v1` vs. `v2` (FIM + Mezcla Moderna)

<div align="center">
  <img src="docs/nexora_v1_vs_v2.svg" alt="Comparativa real de benchmarks entre fullstack-27m v1 y v2" width="100%" />
</div>

| Prueba Oficial (validadores `ast.parse` + TypeScript 5.x) | `v1` (`15,260` pasos) | **`v2` (`18,310` pasos FIM)** | Lectura honesta |
| :--- | :---: | :---: | :--- |
| **Relleno FIM (200 casos): pérdida del medio vs `v1`** *(menor mejor)* | `1.000` | **`0.834×`** | **Gana `v2`** (objetivo principal) |
| **Relleno FIM: similitud / coincidencia exacta** | `0.257` / `2.0 %` | **`0.302` / `4.5 %`** | **Más del doble** de aciertos exactos |
| **Fragmentos desde cero, sintaxis estricta (`256 / 512` tok, `rep=1.1`)** | `46 %` / `63 %` | `45 %` / **`72 %`** | **Gana `v2`** en archivos completos |
| **Suite 20 prompts del dominio — «En tema» (`rep=1.1`)** | `69 %` | **`82 %`** | Mayor adherencia a frameworks |
| **Relleno FIM: el código resultante parsea** | **`44.5 %`** | `35.5 %` | **Pierde `v2`** (a veces no encuentra dónde cerrar) |
| **Suite 20 prompts — sintaxis estricta (`rep=1.1` / `1.2`)** | **`63 %`** | `46 %` / `55 %` | **Pierde `v2`** frente a `v1` |
| **30 tareas funcionales con tests (`pass@1`)** | `1.3 %` | `2.0 – 2.7 %` | Sin diferencia demostrable (límite de `20M`) |
| **Velocidad CPU FP32 con caché KV (`4` hilos)** | `90 tok/s` (`9×`) | **`104 tok/s`** (`60–90` en Nexora) | Fluido en tiempo real sin GPU |

### 2. Curvas de Entrenamiento Reales (`v1` y `v2`)

<details open>
<summary><strong>Ver curvas SVG reales de pérdida de validación (v1: 3.44 → 1.477 · v2: 1.494 → 1.360)</strong></summary>

<p align="center">
  <img src="docs/curvas-entrenamiento.svg" alt="Curvas de entrenamiento fullstack-27m v1" width="49%" />
  <img src="docs/curvas-entrenamiento-v2.svg" alt="Curvas de entrenamiento fullstack-27m v2 FIM" width="49%" />
</p>

*(Nota: la pérdida de validación de `v2` se mide sobre `tokens_v2` y no es directamente comparable en valor absoluto con el `1.477` de `v1`.)*

</details>

---

## Arranque Rápido en Cualquier Máquina (Sin Reentrenar)

Los pesos entrenados en modo **solo-modelo (`81.8 MB` `.pt`, `weights_only=True`)** y el tokenizador viven en **[GitHub Releases (`v2.0.0`)](https://github.com/eduardoevz/fullstack-27m/releases/tag/v2.0.0)** con `SHA256SUMS.txt` para mantener limpio el historial Git.

> **Requisitos:** Python `3.11+` (verificado en `3.14`), `pip`, Git y [GitHub CLI (`gh`)](https://cli.github.com/) *(o descarga manual del `.zip` desde la pestaña Releases)*.

```powershell
# 1. Clonar el repositorio
git clone https://github.com/eduardoevz/fullstack-27m.git
cd fullstack-27m

# 2. Instalar PyTorch CPU + dependencias ligeras
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Descargar y verificar SHA-256 de Nexora v2 (81.8 MB .pt + tokenizer-v2.json)
gh auth login
python src/fetch_release.py
#    (Alternativa sin gh CLI: descarga el .zip desde Releases y usa `python src/fetch_release.py --from-dir C:\Users\<usuario>\Downloads`)
#    (Opcional: agrega `--include-v1` para descargar también los pesos históricos v1)

# 4. Abrir Nexora en tu navegador (http://127.0.0.1:8765)
.\demo_nexora.bat
#    O directamente desde cualquier OS (Windows / Linux / macOS):
python -m src.web.server --config config/nexora_release.json --ckpt release/fullstack-27m-v2.pt
```

### Otros modos rápidos (CLI, muestreo puntual y tests)
```powershell
# CLI interactiva (escribe <CURSOR> donde quieras rellenar)
.\demo_v2.bat

# Generación puntual por línea de comandos
python src/sample.py --config config/nexora_release.json --ckpt release/fullstack-27m-v2.pt --prompt "export default function Nav(" --lang tsx --seed 1

# Ejecutar la suite completa de pruebas unitarias e integración
python -m pytest tests/ -q
```

<details>
<summary><strong>Reentrenar o ejecutar validadores de sintaxis desde cero (opcional)</strong></summary>

```powershell
python src/bench.py                               # Línea base de GFLOPS y tok/s en tu CPU
python src/train.py --resume                      # Entrenar / reanudar (o entrenar*.bat)
python src/eval/syntax_check.py --n 100           # Validez sintáctica (ast + TypeScript 5.x)
python src/eval/run_suite.py                      # Suite de 20 prompts Full Stack
python src/export_weights.py --ckpt <ckpt.pt> --out release/fullstack-27m-v2.pt
```

*Validador JS/TS (solo para correr `syntax_check.py`):* instala `typescript@5` en `C:/llm-fullstack-data/tools` (`npm init -y && npm install typescript@5`). Python se valida con `ast` de la biblioteca estándar.

</details>

---

## Qué Hace Bien, Qué No y Limitaciones Reales

- **Bien:** genera estructura reconocible de **React, Express, NestJS y FastAPI**, imports plausibles, JSX bien formado, respeta sangría y sintaxis a corto alcance (`72 %` sintaxis estricta en fragmentos de `512` tok) y reduce la pérdida FIM en `-16.6 %` frente a `v1`.
- **Mal / Limitaciones:**
  - Con `20.45 M` parámetros resuelve solo **`2–3 %` (`pass@1`)** en tareas funcionales con pruebas: **sirve para autocompletar fragmentos cortos, no para escribir funciones correctas listas para producción**.
  - En relleno FIM solo parsea el **`35.5 %`** (a veces no encuentra dónde detenerse).
  - Ventana de contexto de **`512` tokens** (se pierde en archivos largos, inventa APIs o cambia de framework de FastAPI a Flask; Next.js `0.1 %` y FastAPI `< 0.1 %` tienen poca presencia en el corpus).
  - Las transcripciones reales sin editar están en [`samples/suite-20-prompts.md`](samples/suite-20-prompts.md), [`samples/demo-cli.md`](samples/demo-cli.md) y [`samples/demo-cli-v2.md`](samples/demo-cli-v2.md).

---

## Estructura y Bitácora de Fases (`00–14`)

<details>
<summary><strong>Ver arquitectura de carpetas del repositorio</strong></summary>

```text
fullstack-27m/
├── config/                 # Configs JSON (nexora_release.json portable + model_27m/v2*.json)
├── src/
│   ├── model/              # Transformer Llama-style (gpt.py, rope.py) con caché KV
│   ├── tokenizer/          # BPE byte-level propio + extensión FIM + comparador 16k/32k
│   ├── data/               # Ingesta Parquet streaming, filtros de dominio y deduplicación
│   ├── training/           # Loop CPU, checkpoints atómicos, FIM, control de sesiones
│   ├── eval/               # ast/TS5 syntax_check, FIM eval/monitor/boundary, tareas pass@1
│   ├── web/                # Nexora: servidor SSE stdlib + static/{index.html,app.css,app.js}
│   ├── sample.py / cli.py  # Generación (min_p, rep_penalty, banned_ids) y CLI <CURSOR>
│   ├── export_weights.py   # Exportador solo-pesos (245 MB -> 81.8 MB, weights_only=True)
│   └── fetch_release.py    # Descargador automático SHA-256 desde GitHub Releases
├── tests/                  # 34 módulos pytest (~356 pruebas unitarias e integración)
├── benchmarks/             # JSONs reproducibles de baseline, sintaxis, FIM, INT8 y tareas
├── samples/                # GIF real de Nexora, capturas y transcripciones sin editar
├── docs/                   # Planes, guía de sesiones, curvas SVG y gráficos comparativos
└── avance/                 # Bitácora honesta fase por fase (fase-00 a fase-14)
```

</details>

- **Bitácora completa (`15` fases documentadas con cifras y desviaciones):** [`avance/README.md`](avance/README.md)
- **Plan de implementación y plan de mejoras `v1 → v2`:** [`docs/plan-implementacion.md`](docs/plan-implementacion.md) · [`docs/plan-mejoras-modelo.md`](docs/plan-mejoras-modelo.md)
- **Licencia del código:** [`MIT License`](LICENSE)

---

<div align="center">
  <sub>El valor central de este repositorio es el pipeline de ingeniería completo, las 356 pruebas automatizadas y las decisiones medidas sin adornos sobre CPU doméstica.</sub>
</div>
