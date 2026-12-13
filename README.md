# Prueba Técnica - Python Engineer

Este repositorio contiene la solución completa a los dos ejercicios prácticos requeridos en la prueba técnica:

1. **[Ejercicio 1: Generador de Imágenes Publicitarias](ejercicio_1/README.md)**: Generación programática de piezas publicitarias multimodales (1:1, 16:9 y 9:16) para la marca *Kora Café de Altura* mediante el SDK oficial de Google Gemini (`google-genai`), integrando el logotipo oficial y produciendo un manifiesto de ejecución trazable.
2. **[Ejercicio 2: Agente de Consulta en Telegram con LangGraph](ejercicio_2/README.md)**: Bot interactivo de Telegram con arquitectura RAG basada en una fuente web oficial. Utiliza **LangGraph** para orquestar el flujo conversacional, **PostgreSQL con pgvector** para búsqueda vectorial con índice HNSW (3072 dimensiones con `gemini-embedding-2`), y **MongoDB** (`MongoDBSaver`) para la persistencia del estado y memoria conversacional por usuario.

---

## 📁 Estructura del Repositorio

- [ejercicio_1/](ejercicio_1/) - Código fuente, configuración y Dockerfile del generador de imágenes.
  - [ejercicio_1/main.py](ejercicio_1/main.py) - Script principal CLI.
  - [ejercicio_1/config.py](ejercicio_1/config.py) - Parámetros de generación y prompts.
  - [ejercicio_1/docker-compose.yml](ejercicio_1/docker-compose.yml) - Configuración para Docker Compose.
  - [ejercicio_1/README.md](ejercicio_1/README.md) - Documentación detallada del Ejercicio 1.
- [ejercicio_2/](ejercicio_2/) - Agente conversacional de consulta en Telegram.
  - [ejercicio_2/main.py](ejercicio_2/main.py) - Punto de entrada del bot y ciclo de vida de conexiones.
  - [ejercicio_2/graph.py](ejercicio_2/graph.py) - Definición del grafo de LangGraph (retrieve + generate).
  - [ejercicio_2/rag.py](ejercicio_2/rag.py) - Motor RAG con scraping (`trafilatura`), chunking y `pgvector`.
  - [ejercicio_2/bot.py](ejercicio_2/bot.py) - Manejadores de Telegram (/start, /help, /reset, mensajes).
  - [ejercicio_2/config.py](ejercicio_2/config.py) - Variables de entorno y configuración centralizada.
  - [ejercicio_2/docker-compose.yml](ejercicio_2/docker-compose.yml) - Orquestación de PostgreSQL (pgvector), MongoDB y Bot.
  - [ejercicio_2/.dockerignore](ejercicio_2/.dockerignore) - Exclusiones para el contexto de compilación de Docker.
  - [ejercicio_2/README.md](ejercicio_2/README.md) - Documentación detallada del Ejercicio 2.
- [.gitignore](.gitignore) - Reglas globales de exclusión de Git para caché, entornos virtuales, credenciales y volúmenes de datos.

---

## 🛠️ Requisitos Previos

- **Python 3.11 o superior** (para ejecución nativa en terminal).
- **Docker** y **Docker Compose** (para ejecución en contenedores).
- **Google Gemini API Key**: Obtenida en [Google AI Studio](https://aistudio.google.com/).
- **Telegram Bot Token** (requerido para el Ejercicio 2): Obtenido a través de [@BotFather](https://t.me/BotFather) en Telegram.

---

## 1️⃣ Ejercicio 1: Generador de Imágenes Publicitarias

### Configuración de Variables de Entorno

Accede al directorio del ejercicio y genera el archivo de entorno a partir de la plantilla:

```bash
cd ejercicio_1
cp .env.example .env
```

Edita [ejercicio_1/.env](ejercicio_1/.env) y define tu API Key:

```env
GEMINI_API_KEY=tu_api_key_de_gemini
GEMINI_MODEL_ID=gemini-3.1-flash-image
GEMINI_IMAGE_SIZE=1K
PROMPT_LANGUAGE=Spanish
```

### Ejecución con Docker Compose (Recomendado)

Desde el directorio [ejercicio_1/](ejercicio_1/):

```bash
docker compose up --build
```

El contenedor generará las tres imágenes publicitarias en formatos `1:1`, `16:9` y `9:16` junto al archivo `manifest_*.json` en la carpeta [ejercicio_1/output/](ejercicio_1/output/).

### Ejecución en Terminal / CLI (Python Local)

1. Crear y activar el entorno virtual:
   ```bash
   cd ejercicio_1
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar el script:
   ```bash
   python main.py
   ```

Los archivos generados se guardarán automáticamente en [ejercicio_1/output/](ejercicio_1/output/).

---

## 2️⃣ Ejercicio 2: Agente de Consulta en Telegram con LangGraph

### Configuración de Variables de Entorno

Accede al directorio del ejercicio y genera el archivo de entorno:

```bash
cd ejercicio_2
cp .env.example .env
```

Edita [ejercicio_2/.env](ejercicio_2/.env) con tus credenciales y configuración:

```env
# Credenciales principales
TELEGRAM_BOT_TOKEN=tu_token_de_botfather
GEMINI_API_KEY=tu_api_key_de_gemini

# Modelos
GEMINI_MODEL=gemini-3.8-flash
EMBEDDINGS_MODEL=gemini-embedding-2
EMBEDDING_DIM=3072

# Base de datos PostgreSQL con pgvector
POSTGRES_USER=bot_user
POSTGRES_PASSWORD=admin12345
POSTGRES_DB=bot_db
POSTGRES_HOST=postgres
POSTGRES_PORT=5440

# Base de datos MongoDB para Checkpoints de LangGraph
MONGO_USER=mongo_admin
MONGO_PASSWORD=admin12345
MONGO_DB=checkpointing_db
MONGO_HOST=mongodb
MONGO_PORT=27020

# Parámetros RAG y fuente web
WEB_SOURCE_URL=https://es.wikipedia.org/wiki/Inteligencia_artificial
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
RETRIEVAL_K=4
LOG_LEVEL=INFO
```

### Ejecución con Docker Compose (Recomendado)

Docker Compose levanta de forma coordinada el contenedor de PostgreSQL (`pgvector/pgvector:pg16`), MongoDB (`mongo:7`) y el bot de Telegram (`ejercicio_2_telegram_bot`):

```bash
cd ejercicio_2
docker compose up --build
```

- En el primer inicio, descargará y limpiará el contenido de la fuente web, generará los embeddings con `gemini-embedding-2` y los indexará en la tabla `web_document_embeddings` de PostgreSQL con índice HNSW.
- A continuación, iniciará el servicio de escucha de Telegram mediante polling.

Para detener los servicios:
```bash
docker compose down
```

### Ejecución en Terminal / CLI (Python Local)

Para ejecutar el código de [ejercicio_2/main.py](ejercicio_2/main.py) directamente desde tu terminal local:

1. **Levantar las bases de datos en Docker** (PostgreSQL con pgvector y MongoDB):
   ```bash
   docker run -d --name local_postgres \
     -e POSTGRES_USER=bot_user \
     -e POSTGRES_PASSWORD=admin12345 \
     -e POSTGRES_DB=bot_db \
     -p 5432:5432 \
     pgvector/pgvector:pg16

   docker run -d --name local_mongodb \
     -e MONGO_INITDB_ROOT_USERNAME=mongo_admin \
     -e MONGO_INITDB_ROOT_PASSWORD=admin12345 \
     -e MONGO_INITDB_DATABASE=checkpointing_db \
     -p 27017:27017 \
     mongo:7
   ```

2. **Ajustar [ejercicio_2/.env](ejercicio_2/.env) para ejecución local**:
   Modifica las variables de host y puerto para conectar a localhost:
   ```env
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   MONGO_HOST=localhost
   MONGO_PORT=27017
   ```

3. **Crear y activar el entorno virtual**:
   ```bash
   cd ejercicio_2
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Iniciar el bot**:
   ```bash
   python main.py
   ```

### Interacción en Telegram

Una vez iniciado el bot, búscalo en tu aplicación de Telegram y prueba los siguientes comandos:
- `/start`: Recibe el mensaje de bienvenida y el enlace a la fuente oficial indexada.
- `/help`: Consulta el alcance, reglas de fidelidad y funcionamiento de la memoria conversacional.
- `/reset`: Borra los checkpoints y el historial del usuario almacenados en MongoDB para comenzar una sesión limpia.
- *Mensaje libre*: Realiza consultas técnicas o conceptuales sobre el tema indexado.
