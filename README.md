# RAGBooks 📚

Un sistema **RAG (Retrieval Augmented Generation)** que permite hacer preguntas sobre resúmenes de libros usando inteligencia artificial. El sistema busca en una base de datos vectorial y genera respuestas usando Google Gemini.

## ¿Qué es RAG?

RAG combina recuperación de información con generación de texto. El sistema:
1. **Recupera** los documentos más relevantes de una base de datos vectorial
2. **Genera** respuestas contextualizadas usando un LLM basado en esos documentos

Esto asegura que las respuestas sean precisas y basadas en los datos reales.

## Características ✨

- 🔍 Búsqueda vectorial inteligente usando embeddings de Google
- 🤖 Generación de respuestas con Google Gemini 1.5 Flash
- 📊 Procesamiento de datos de libros desde archivos de texto
- 💾 Almacenamiento persistente con ChromaDB
- 🚀 Interfaz interactiva por línea de comandos

## Requisitos previos 📋

- Python 3.8+
- Una API Key de Google (Gemini API)

## Instalación 🛠️

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/RAGbooks.git
cd RAGbooks
```

### 2. Crear un entorno virtual

```bash
# En Windows
python -m venv .venv
.venv\Scripts\activate

# En macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar API Key

Crea un archivo `.env` en la raíz del proyecto:

```env
GEMINI_API_KEY=tu-api-key-aqui
```

Obtén tu API Key desde: https://ai.google.dev/

## Uso 🚀

### Ejecutar el pipeline RAG

```bash
python main.py
```

El programa cargará los resúmenes de libros, creará la base de datos vectorial y esperará tus preguntas:

```
Question: ¿Cuál es el tema principal del libro?
Answer: [La respuesta generada por Gemini basada en los resúmenes]
```

## Estructura del proyecto 📁

```
RAGbooks/
├── main.py                 # Script principal - Pipeline RAG completo
├── RAG.py                  # Clase RAG - Lógica reutilizable
├── booksummaries.txt       # Dataset con resúmenes de libros
├── books.csv              # Información adicional de libros
├── requirements.txt       # Dependencias del proyecto
├── vectorstore/           # Base de datos vectorial (ChromaDB)
└── README.md              # Este archivo
```

## Dependencias 📦

- **pandas**: Manipulación de datos
- **langchain**: Orquestación de RAG
- **langchain-google-genai**: Integración con Google Gemini
- **chromadb**: Base de datos vectorial
- **tiktoken**: Tokenización
- **python-dotenv**: Gestión de variables de entorno

## Cómo funciona 🔧

### 1. Carga de datos
```python
df = load_data_from_txt('booksummaries.txt')
```
Lee los resúmenes de libros del archivo de texto.

### 2. Creación de documentos
```python
docs = documents_from_dataframe(sample)
```
Convierte los datos en documentos de LangChain.

### 3. Segmentación
```python
segmented_docs = segmentation(docs)
```
Divide documentos grandes en chunks más pequeños para mejor búsqueda.

### 4. Embeddings vectoriales
```python
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
```
Convierte texto a vectores numéricos.

### 5. Base de datos vectorial
```python
vectorstore = Chroma.from_documents(segmented_docs, embeddings)
```
Almacena los embeddings para búsqueda rápida.

### 6. Generación de respuestas
```python
rag_chain = create_retrieval_chain(retriever, llm_chain)
```
Combina retrieval + LLM para respuestas contextualizadas.

## Ejemplos de uso 💬

```python
# Pregunta: ¿Qué libros hablan sobre guerra?
# El sistema buscará resúmenes relevantes y generará una respuesta

# Pregunta: ¿Cuáles son los géneros principales?
# Respuesta personalizada basada en los datos del vectorstore
```

## Notas importantes ⚠️

- La muestra usa 50 libros por defecto para evitar errores de API
- Cada consulta al modelo Gemini tiene un costo asociado
- La primera ejecución crea la base de datos vectorial (puede tardar)
- Las siguientes ejecuciones reutilizan la base de datos existente

## Posibles mejoras 🚀

- [ ] Interfaz web con Streamlit
- [ ] Soporte para más formatos de datos
- [ ] Caché de consultas frecuentes
- [ ] Evaluación automática de respuestas
- [ ] Integración con otros LLMs

## Licencia 📄

Este proyecto está disponible bajo la licencia MIT.

## Contribuciones 🤝

Las contribuciones son bienvenidas. Por favor:
1. Fork el repositorio
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## Contacto 📧

Preguntas o sugerencias? Abre un issue en GitHub.

---

**Hecho con ❤️ usando LangChain, Google Gemini y ChromaDB**
