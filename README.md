# Agente Académico

## 1. ¿Qué es?

El **Agente Académico** es un asistente conversacional que responde preguntas sobre artículos científicos tipo **survey publicados en revistas Q1**. Funciona con **RAG** (*Retrieval-Augmented Generation*): antes de responder, el agente busca en el artículo los fragmentos relevantes y construye la respuesta solo con ellos.

**Función principal:** dar respuestas fundamentadas en el artículo, **citando la sección y la página** de donde sale la información. Si la pregunta no se puede responder con el artículo, el agente lo dice en lugar de inventar.

**Artículos indexados actualmente:**

| Artículo | Tema |
|---|---|
| *Unmasking deepfakes: A systematic review of deepfake detection and generation techniques* | Detección y generación de deepfakes |
| *ChatGPT in higher education* | Uso de ChatGPT en la educación superior |

La evidencia del cuartil Q1 está en [docs/evidencia_q1.md](docs/evidencia_q1.md).

**Integrantes:** Yuting Lin · Pedro Palafox

**Repositorio:** https://github.com/Pedro-Palafox/Agente-Academico.git

--- 

## 2. Cómo usarlo

### Opción recomendada: entrar al link (no hay que instalar nada)

El proyecto ya está desplegado. Solo hay que abrir:

👉 **https://thinner-audibly-refill.ngrok-free.dev**

1. Escribe tu pregunta en el chat (por ejemplo: *"¿Qué es un deepfake?"*).
2. El agente responde y muestra las **fuentes** (sección · página) de cada respuesta.
3. La conversación conserva el historial, así que puedes hacer preguntas de seguimiento.

**Panel de administración:** https://thinner-audibly-refill.ngrok-free.dev/admin 
Requiere usuario y contraseña (los tiene el equipo). Muestra tokens de entrada y salida, preguntas y respuestas, tiempo promedio de ejecución, latencia por etapa, uso por modelo, efecto de la caché y resultados de la evaluación.

> **Cómo está desplegado:** el frontend (React) está en **Vercel**. El backend, las bases de datos y los modelos corren con Docker en nuestra PC con GPU y se exponen a internet con **ngrok** (`https://thinner-audibly-refill.ngrok-free.dev`).

### Opción alternativa: levantarlo en tu propia máquina

Requisitos: GPU NVIDIA (8 GB de VRAM o más), Docker con soporte de GPU, cuenta de Hugging Face y de ngrok.

```bash
cp .env.example .env          # completar contraseñas, HF_TOKEN, NGROK_AUTHTOKEN y modelos (ver sección 5)
cp mi-survey.pdf data/papers/  # el artículo a indexar
docker compose up -d           # la primera vez descarga modelos (15 a 40 min)
docker compose ps              # esperar a que todos estén "healthy"
```

- UI: http://localhost:8080 · Panel: http://localhost:8080/admin
- Reingerir artículos: `docker compose run --rm ingest python -m ingest.ingest --force`

---

## 3. Herramientas y versiones

| Herramienta | Versión | Para qué sirve en el proyecto |
|---|---|---|
| **Docker** (Docker Desktop + Compose v2) | Compose v2, WSL2 | Empaqueta todos los servicios en contenedores. Todo el sistema se levanta con un solo `docker compose up -d`, con healthchecks, volúmenes persistentes y configuración en `.env`. |
| **vLLM** | 0.11.0 (`vllm/vllm-openai:v0.11.0`) | Servidor de inferencia en GPU. Sirve el modelo principal **Qwen2.5-7B-Instruct-AWQ**, que razona, llama a las herramientas y redacta las respuestas, con una API compatible con OpenAI. |
| **Ollama** | imagen `ollama/ollama:latest` | Servidor de modelos alterno. Tiene **Nemotron-3-Nano** como modelo de respaldo: si vLLM falla, basta con cambiar `AGENT_BACKEND=ollama`. |
| **Pydantic AI** | 2.75.0 (`pydantic-ai-slim[openai]`) | Framework del agente. Define las herramientas (búsqueda en el artículo, índice de secciones), la salida tipada `RespuestaAgente` (respuesta, citas, si es respondible y confianza) y un validador que rechaza citas inventadas. |
| **Hugging Face** | `transformers` ≥ 4.46, `sentence-transformers` ≥ 3.2 | De aquí se descargan los modelos: embeddings **Nemotron-3-Embed-1B**, el reranker **llama-nemotron-rerank-1b-v2** y Qwen2.5-7B-Instruct-AWQ. |
| **Docling** | ≥ 2.50 | Convierte el PDF del artículo conservando su estructura (secciones, tablas, figuras con pie y referencias) y lo divide en fragmentos jerárquicos con metadatos de sección y página. |
| **OpenSearch** | 2.17.1 | Base de búsqueda. Guarda los fragmentos con sus vectores en un índice **k-NN** (HNSW, coseno, dimensión 2048) y hace **búsqueda híbrida**: léxica (BM25) más vectorial. |
| **PostgreSQL** | 16 (`postgres:16-alpine`) | Base de datos relacional. Guarda conversaciones, mensajes, citas, fragmentos recuperados, tokens, latencias y evaluaciones, con un esquema normalizado ([docs/esquema_bd.md](docs/esquema_bd.md)). Es la fuente de datos del panel /admin. |
| **Redis** | 7 (`redis:7-alpine`) | Caché en memoria de respuestas y de embeddings de consultas. Una pregunta repetida se responde casi al instante; el efecto en la latencia se mide en el panel /admin. |
| **React** | 18.3.1 (Vite 5.4.11, Recharts 2.13.3) | Interfaz de usuario: chat con historial, estados de carga y error, fuentes de cada respuesta, y panel /admin con gráficas y filtros. |
| **ngrok** | imagen `ngrok/ngrok:latest` (agente v3) | Expone el backend local a internet con un dominio fijo, para que el frontend en Vercel pueda conectarse a nuestra PC. |
| **Vercel** | — (plataforma) | Aloja el frontend de React y da el link público del proyecto. |

Otras dependencias: Python 3.11, FastAPI ≥ 0.115, nginx (sirve el frontend dentro de Docker).

---

## 4. Arquitectura

```mermaid
flowchart LR
    U([Usuario]) -->|HTTPS| VC["Vercel<br/>Frontend React"]
    VC -->|/api| NG[ngrok]

    subgraph PC["PC con GPU (Docker Desktop)"]
      NG --> FE["nginx"]
      FE --> BE["Backend FastAPI<br/>Agente Pydantic AI"]
      BE -->|modelo principal| VL["vLLM<br/>Qwen2.5-7B-Instruct-AWQ"]
      BE -.->|respaldo| OL["Ollama<br/>Nemotron-3-Nano"]
      BE -->|búsqueda híbrida BM25 + k-NN| OS[(OpenSearch)]
      BE -->|embeddings + rerank en CPU| HF["Modelos Hugging Face<br/>Nemotron Embed / Rerank"]
      BE -->|caché| RD[(Redis)]
      BE -->|conversaciones y métricas| PG[(PostgreSQL)]
      PDF[/PDFs de los surveys/] --> IN["Ingesta<br/>Docling"]
      IN -->|fragmentos + metadatos + vectores| OS
      IN -->|documentos| PG
    end
```

**Flujo de una pregunta**

1. El usuario escribe en el chat (Vercel). La pregunta llega al backend a través de ngrok.
2. Si la pregunta ya está en **Redis**, se responde desde la caché.
3. Si no, el **agente Pydantic AI** (modelo en vLLM) llama a la herramienta `buscar_en_articulo`: se genera el embedding de la consulta, se hace la búsqueda híbrida en **OpenSearch** y se queda con los 3 fragmentos más relevantes.
4. El agente responde solo con esos fragmentos y devuelve una salida tipada con sus citas. El validador comprueba que cada cita corresponda a un fragmento recuperado; la sección y la página se toman de los metadatos reales, no del modelo.
5. El backend guarda pregunta, respuesta, citas, tokens y latencia por etapa en **PostgreSQL**, y la UI muestra la respuesta con sus fuentes.

---

## 5. Hardware y justificación de los modelos

**Hardware utilizado:**

| Componente | Detalle |
|---|---|
| Equipo | Laptop Hasee (神舟) Ares T8 (战神 T8) |
| CPU | Intel Core i9-13900HX (24 núcleos / 32 hilos, hasta 5.4 GHz) |
| GPU | NVIDIA RTX 4070 Laptop, 8 GB de VRAM |
| RAM total | 32 GB DDR5 |
| RAM asignada a Docker | 15.5 GB |
| Sistema | Windows con Docker Desktop (WSL2) |

**Configuración de vLLM que usamos:** `VLLM_GPU_UTIL=0.84`, `VLLM_MAX_MODEL_LEN=12288`, `--max-num-seqs 4`, `--enforce-eager`, `--tool-call-parser hermes`, `RETRIEVAL_TOP_K=3`.

**¿Por qué cada modelo?**

- **Qwen2.5-7B-Instruct-AWQ en vLLM (modelo principal).** Con 8 GB de VRAM el modelo sugerido Qwen2.5-VL-7B no cabe. Probamos Qwen2.5-VL-3B-AWQ: era estable, pero razonaba mal y daba respuestas pobres. La versión de 7B cuantizada a 4 bits (AWQ) cabe en la GPU, hace *tool calling* fiable y responde correctamente con citas. A cambio, perdemos la parte de visión (preguntas sobre la imagen de figuras y tablas); las tablas sí se indexan como texto gracias a Docling.
- **Nemotron-3-Nano en Ollama (respaldo).** Era el modelo sugerido para el agente, pero no cabe en la VRAM junto a vLLM y en CPU corría a unos 1.2 tokens por segundo, demasiado lento para una demo. Lo dejamos en Ollama como respaldo: se activa con `AGENT_BACKEND=ollama` en una máquina con más VRAM.
- **Nemotron-3-Embed-1B (embeddings, dimensión 2048).** Es multilingüe, así que las preguntas en español encuentran texto en inglés. Corre en **CPU** para dejar toda la VRAM a vLLM.
- **llama-nemotron-rerank-1b-v2 (reranker, opcional).** Reordena los candidatos de la búsqueda híbrida antes de pasarlos al agente. También corre en CPU y se desactiva con `RERANK_ENABLED=false`.
- **`top_k = 3` y `max_model_len = 12288`.** Con 3 fragmentos de hasta 512 tokens, el contexto, el historial y las instrucciones caben en 12k tokens, que es lo máximo que permite la VRAM libre.

---

## 6. Evaluación

```bash
docker compose exec backend python -m eval.eval_retrieval        # bm25 vs knn vs híbrida vs híbrida+rerank
docker compose exec backend python -m eval.run_eval --label final # 15+ preguntas con LLM como juez
docker compose exec backend python -m eval.bench_cache           # efecto de Redis en la latencia
```

Los resultados quedan en `backend/eval/resultados/` y en la pestaña **Evaluación** de /admin.

---

## 7. Seguridad

- No hay credenciales en el repositorio: todo está en `.env`, que está en `.gitignore`. La plantilla es `.env.example`.
- PostgreSQL, Redis, OpenSearch, vLLM y Ollama no publican puertos; solo son accesibles dentro de la red de Docker.
- `/admin` está protegido con login y token JWT.
