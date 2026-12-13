# Ejercicio 2: Bot de Soporte en Telegram con Contexto Web (LangGraph)

Bot de Telegram inteligente basado en **LangGraph** y **Google Gemini**, capaz de responder consultas de los usuarios fundamentándose **estricta y exclusivamente** en el contenido de una fuente web pública (por defecto, el artículo de Wikipedia sobre [Inteligencia Artificial](https://es.wikipedia.org/wiki/Inteligencia_artificial)).

Mantiene memoria conversacional multi-turno por usuario persistida en una base de datos **MongoDB** mediante el checkpointer oficial `MongoDBSaver`, mientras que los vectores y embeddings del contenido web se gestionan en **PostgreSQL con la extensión `pgvector`**.

---

## 🏗️ Arquitectura del Sistema

```
[ Usuario de Telegram ]
          │
          ▼ (Mensajes / Comandos)
[ python-telegram-bot v21 ]
          │
          ├─► /start, /help, /reset
          ├─► Extrae chat.id -> thread_id
          ▼
[ LangGraph StateGraph ]
          │
          ├── [ Checkpointer: MongoDBSaver ] ◄──► [ MongoDB 7 ]
          │   (Persistencia de estado, mensajes e historial por thread_id)
          │
          ├── [ Nodo 1: retrieve ]
          │   └── Consulta pgvector en PostgreSQL (Embeddings: gemini-embedding-2, 3072 dims)
          │       Busca por distancia coseno HNSW y extrae top-k fragmentos relevantes
          │
          └── [ Nodo 2: generate ]
              └── ChatGoogleGenerativeAI (gemini-3.8-flash, temp=0.0)
                  System Prompt con regla estricta de fidelidad a la fuente
```

---

## 🧠 Flujo de Trabajo en LangGraph (Workflow Graph)

El agente orquesta la recuperación contextual y la síntesis mediante un grafo de estados compilado con **LangGraph** y persistido en **MongoDB**:

![Diagrama del Grafo de LangGraph](langgraph_workflow.jpg)

### Descripción de los Nodos del Grafo

```mermaid
graph TD
    START([START: Inicio de Consulta]) --> retrieve[1. retrieve_node<br/>Búsqueda Semántica pgvector]
    retrieve --> generate[2. generate_node<br/>Síntesis Grounded Gemini LLM]
    generate --> END_NODE([END: Respuesta al Usuario])

    subgraph RAG [PostgreSQL + pgvector]
        DB[(Tabla: web_document_embeddings<br/>3072 dims - HNSW halfvec)]
    end
    retrieve -.->|Vector Query <=>| DB
    DB -.->|Top-k Chunks Contexto| retrieve

    subgraph Memory [MongoDB 7]
        MONGO[(MongoDBSaver<br/>Colección: checkpoints)]
    end
    generate -.->|Persistencia de Estado por thread_id| MONGO
```

1. **Estado del Grafo (`AgentState`)**:
   - `messages`: Secuencia acumulativa de mensajes del hilo conversacional administrados con el reductor `add_messages`.
   - `context`: Lista de fragmentos de texto relevantes recuperados para el turno actual.

2. **Nodo `retrieve_node`**:
   - Extrae el último mensaje del usuario desde el historial.
   - Genera el vector de embedding de 3072 dimensiones con `gemini-embedding-2`.
   - Consulta PostgreSQL ejecutando la búsqueda por distancia coseno con pgvector (`<=>`) aprovechando el índice HNSW.
   - Retorna los fragmentos de texto más cercanos al estado.

3. **Nodo `generate_node`**:
   - Concatena los fragmentos del contexto recuperado.
   - Inyecta el `SystemMessage` con las directivas estrictas de respuesta (anti-alucinación, fidelidad a la fuente y tono de asistente de consulta).
   - Invoca a `ChatGoogleGenerativeAI` (`gemini-3.8-flash`, temperatura 0.0) preservando el historial para preguntas de seguimiento.

4. **Persistencia con `MongoDBSaver`**:
   - Cada nodo guarda el estado intermedio y final en MongoDB asociado al identificador único del usuario (`thread_id`).
   - El comando `/reset` ejecuta `adelete_thread(thread_id)` para purgar el historial en la base de datos.

---

## 📋 Características Principales

1. **Extracción y Limpieza Web Efectiva**:
   - Uso de `trafilatura` y `httpx` para descargar y depurar el HTML eliminando encabezados, menús de navegación, enlaces irrelevantes, tablas de referencia y sintaxis wiki.
   - Segmentación recursiva en fragmentos con solapamiento (`RecursiveCharacterTextSplitter`).
   - Almacenamiento e indexación vectorial en **PostgreSQL con la extensión `pgvector`** e índice HNSW por distancia coseno (`vector_cosine_ops`), persistiendo todo en base de datos.

2. **Memoria Conversacional y Persistencia con MongoDB**:
   - Integración nativa de `MongoDBSaver` de LangGraph (`langgraph-checkpoint-mongodb`).
   - El historial se mantiene por usuario (`thread_id`), permitiendo realizar preguntas de seguimiento con contexto ("¿Quién fue su creador?", "¿En qué año ocurrió?").
   - Comando `/reset` para eliminar los checkpoints del usuario en MongoDB mediante `adelete_thread` y reiniciar la sesión de forma inmediata.

3. **Respuestas Estrictamente Basadas en la Fuente**:
   - Configuración de temperatura a `0.0`.
   - Instrucciones de sistema estrictas que prohíben el uso de conocimiento previo. Si un dato no figura en la fuente web, el bot responderá con total claridad:
     > *"Lo siento, esta información no está disponible en la fuente consultada (URL)."*

4. **Resiliencia y Manejo de Errores**:
   - Manejo de excepciones en llamadas a APIs externas (Telegram, Google Gemini, PostgreSQL, MongoDB).
   - Reintentos automáticos al conectar con PostgreSQL y MongoDB en el arranque.
   - Indicador visual de escritura (`send_chat_action: TYPING`) mientras el bot consulta la base de datos y genera la respuesta.

---

## 🚀 Requisitos Previos

- **Docker** y **Docker Compose** instalados.
- Token de Bot de Telegram (obtenido a través de [@BotFather](https://t.me/BotFather)).
- API Key de Google Gemini ([Google AI Studio](https://aistudio.google.com/)).

---

## 🤖 Cómo Obtener el Bot Token en Telegram (@BotFather)

Para conectar este proyecto con Telegram necesitas un token de API oficial generado por BotFather:

1. Abre la aplicación de **Telegram** en tu móvil o escritorio.
2. Busca el bot oficial **[@BotFather](https://t.me/BotFather)** (verificado con tilde azul) y presiona **Iniciar** (`/start`).
3. Envía el comando:
   ```text
   /newbot
   ```
4. Asigna un **nombre público** para tu bot (por ejemplo: `Soporte Técnico IA`).
5. Asigna un **nombre de usuario (*username*)** único que debe terminar obligatoriamente en `bot` (por ejemplo: `mi_soporte_ia_bot`).
6. BotFather generará tu credencial con un formato similar a:
   ```text
   7123456789:AAFlkJ9dK3l-xYzA98BcdEFghIJKLMNOpqR
   ```
7. Copia esa cadena y pégala en la variable `TELEGRAM_BOT_TOKEN` de tu archivo `.env`.

---

## ⚙️ Configuración (.env)

Copia el archivo de ejemplo y completa tus credenciales:

```bash
cp .env.example .env
```

Edita `.env` con tus datos:

```env
# Telegram
TELEGRAM_BOT_TOKEN=123456789:ABCDefghIJKlmnoPQRstuvWxyz

# Google Gemini
GEMINI_API_KEY=AIzaSyD-xxxxxxxxxxxxxxxxxxxx

# PostgreSQL (pgvector RAG)
POSTGRES_USER=bot_user
POSTGRES_PASSWORD=bot_password
POSTGRES_DB=bot_db
POSTGRES_HOST=postgres
POSTGRES_PORT=5432

# MongoDB (LangGraph Checkpoints)
MONGO_USER=mongo_admin
MONGO_PASSWORD=mongo_password
MONGO_DB=checkpointing_db
MONGO_HOST=mongodb
MONGO_PORT=27017

# Web Source
WEB_SOURCE_URL=https://es.wikipedia.org/wiki/Inteligencia_artificial

# RAG & Embeddings
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RETRIEVAL_K=4
EMBEDDING_DIM=3072
GEMINI_MODEL=gemini-3.8-flash
EMBEDDINGS_MODEL=gemini-embedding-2
```

---

## 🐳 Ejecución con Docker Compose (Recomendado)

Inicia PostgreSQL (pgvector), MongoDB y el bot con un solo comando:

```bash
docker compose up --build
```

Docker Compose verificará la salud de PostgreSQL (`pg_isready`) y de MongoDB (`mongosh ping`) antes de iniciar el bot de Telegram. En el primer inicio, descargará el artículo web, guardará los vectores en PostgreSQL y creará las colecciones e índices de checkpoint en MongoDB.

Para detener el servicio:
```bash
docker compose down
```

---

## 💻 Ejecución Local (CLI / Terminal)

Si prefieres ejecutar el bot directamente en tu entorno Python:

1. **Levantar PostgreSQL con pgvector y MongoDB**:
   ```bash
   docker run -d --name local_postgres -e POSTGRES_USER=bot_user -e POSTGRES_PASSWORD=bot_password -e POSTGRES_DB=bot_db -p 5432:5432 pgvector/pgvector:pg16
   docker run -d --name local_mongodb -e MONGO_INITDB_ROOT_USERNAME=mongo_admin -e MONGO_INITDB_ROOT_PASSWORD=mongo_password -e MONGO_INITDB_DATABASE=checkpointing_db -p 27017:27017 mongo:7
   ```

2. **Crear y activar entorno virtual**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Ajustar `.env` local**:
   Asegúrate de que `POSTGRES_HOST=localhost` y `MONGO_HOST=localhost` en tu archivo `.env`.

4. **Ejecutar el bot**:
   ```bash
   python main.py
   ```

---

## �️ Estructura de la Base de Datos (PostgreSQL + pgvector)

Los fragmentos de texto y sus representaciones vectoriales se almacenan en la tabla **`web_document_embeddings`** de PostgreSQL con la extensión `pgvector`:

### Definición DDL de la Tabla

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS web_document_embeddings (
    id BIGSERIAL PRIMARY KEY,
    url_hash VARCHAR(32) NOT NULL,
    source_url TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(3072) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Índice para filtrado rápido por fuente web
CREATE INDEX IF NOT EXISTS idx_web_document_embeddings_url_hash
    ON web_document_embeddings (url_hash);

-- Índice vectorial HNSW para búsqueda por distancia coseno (<=>)
-- Nota: Para dimensiones > 2000 (como 3072 de gemini-embedding-2), pgvector requiere halfvec:
CREATE INDEX IF NOT EXISTS idx_web_document_embeddings_cosine
    ON web_document_embeddings USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops);
```

### Descripción de Columnas

| Columna | Tipo | Descripción |
|---|---|---|
| `id` | `BIGSERIAL` | Clave primaria autoincremental única de cada fragmento. |
| `url_hash` | `VARCHAR(32)` | Hash SHA-256 (primeros 12 caracteres) de la URL indexada. Sirve como clave de caché para evitar re-indexaciones redundantes. |
| `source_url` | `TEXT` | URL completa de la página web de origen (ej: `https://es.wikipedia.org/wiki/Inteligencia_artificial`). |
| `chunk_index` | `INTEGER` | Posición ordinal secuencial del fragmento dentro del documento original (`0, 1, 2, ...`). |
| `content` | `TEXT` | Texto plano extraído y limpiado del fragmento. |
| `metadata` | `JSONB` | Diccionario estructurado en formato JSON con metadatos asociados (`{"source": "...", "chunk_id": ...}`). |
| `embedding` | `vector(3072)` | Vector numérico denso de 3072 dimensiones generado por el modelo de embeddings (`gemini-embedding-2`). Configurable vía `EMBEDDING_DIM`. |
| `created_at` | `TIMESTAMPTZ` | Marca temporal con zona horaria de cuándo fue almacenado el vector. |

### Índices de Rendimiento

- **`idx_web_document_embeddings_url_hash`**: Índice estándar B-Tree para filtrar rápidamente los vectores asociados a una URL específica (`WHERE url_hash = %s`).
- **`idx_web_document_embeddings_cosine`**: Índice HNSW (*Hierarchical Navigable Small World*) utilizando la métrica de distancia coseno (`halfvec_cosine_ops`), lo que garantiza búsquedas por similitud semántica con latencia sub-milisegundo.

---

## 💬 Comandos del Bot en Telegram

| Comando | Descripción |
|---|---|
| `/start` | Mensaje de bienvenida, enlace a la fuente oficial e instrucciones de uso. |
| `/help` | Explica las reglas del bot, alcance y formato de preguntas. |
| `/reset` | Limpia los checkpoints del usuario en MongoDB para empezar una nueva sesión. |
| *Cualquier texto* | Pregunta libre sobre el contenido de la fuente web indexada. |

---

## 📂 Estructura de Archivos

```
ejercicio_2/
├── .env.example          # Plantilla de variables de entorno
├── .dockerignore         # Patrones excluidos del contexto de compilación de Docker
├── Dockerfile            # Construcción de imagen optimizada (Python 3.11-slim)
├── docker-compose.yml    # Orquestación de PostgreSQL (pgvector), MongoDB y Bot
├── requirements.txt      # Dependencias oficiales del proyecto
├── README.md             # Esta documentación
├── config.py             # Configuración Pydantic Settings y validaciones
├── rag.py                # Scraping (trafilatura), chunking y pgvector en PostgreSQL
├── graph.py              # Definición del flujo de trabajo de LangGraph (retrieve + generate)
├── langgraph_workflow.jpg# Diagrama exportado del grafo de LangGraph
├── bot.py                # Manejadores de Telegram (/start, /help, /reset, mensajes)
└── main.py               # Entrada principal, ciclo de vida, pool Postgres y MongoDB
```
