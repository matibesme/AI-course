from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

from src.logs import get_logger, short_text

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:latest"
DEFAULT_LLM_MODEL = "llama3.2:3b"
DEFAULT_COLLECTION = "mundiales_football"
DEFAULT_TOP_K = 10
DEFAULT_THRESHOLD = 0.5
logger = get_logger("worldcup_rag")


def _project_root() -> Path:
    """Retorna la raiz del proyecto AI-course."""
    return Path(__file__).resolve().parents[2]


def _default_vector_dir() -> Path:
    return _project_root() / "data" / "vector_db_2"





@lru_cache(maxsize=4)
def _load_vectorstore(
    vector_dir: str,
    collection_name: str,
    embedding_model: str,
) -> Chroma:
    embeddings = OllamaEmbeddings(model=embedding_model)
    return Chroma(
        persist_directory=vector_dir,
        embedding_function=embeddings,
        collection_name=collection_name,
    )


def consumir_rag_mundiales(
    pregunta: str,
    *,
    llm=None,
    llm_model: str = DEFAULT_LLM_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_THRESHOLD,
    vector_dir: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
    history_window: int = 5,
) -> dict[str, Any]:
    """
    Consume la RAG de mundiales y retorna respuesta con fuentes.

    Recupera hasta `top_k` candidatos y filtra por `similarity_threshold`:
    solo se conservan los chunks cuya distancia coseno sea <= threshold.

    Returns:
        {
            "respuesta": str,
            "fuentes": [{"source": str, "page": int | str}],
            "chunks": int,                  # chunks que pasaron el umbral
            "chunks_candidatos": int,       # chunks recuperados antes del filtro
        }
    """
    if not pregunta or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacia.")
    logger.info("consumir_rag_mundiales start | pregunta=%s", short_text(pregunta))

    db_dir = Path(vector_dir) if vector_dir else _default_vector_dir()
    if not db_dir.exists():
        raise FileNotFoundError(
            f"No existe la base vectorial en: {db_dir}. "
            "Genera el indice antes de consumir la RAG."
        )

    vectorstore = _load_vectorstore(
        str(db_dir),
        collection_name,
        embedding_model,
    )

    # --- Recuperar k candidatos con su score de distancia ---
    docs_with_score = vectorstore.similarity_search_with_score(pregunta, k=top_k)
    chunks_candidatos = len(docs_with_score)

    # --- Filtrar por umbral de distancia (menor distancia = más similar) ---
    docs_filtrados = [
        doc for doc, score in docs_with_score
        if score <= similarity_threshold
    ]

    logger.info(
        "RAG filtro | candidatos=%d | pasaron_umbral=%d | threshold=%.2f",
        chunks_candidatos,
        len(docs_filtrados),
        similarity_threshold,
    )

    # Si ningún chunk pasa el umbral, usar los mejores disponibles como fallback
    if not docs_filtrados:
        logger.warning(
            "Ningun chunk paso el umbral %.2f. Usando los %d mejores como fallback.",
            similarity_threshold,
            min(3, chunks_candidatos),
        )
        docs_filtrados = [doc for doc, _ in docs_with_score[:3]]

    if not docs_filtrados:
        logger.info("consumir_rag_mundiales end | sin fragmentos")
        return {
            "respuesta": "No se encontraron fragmentos relevantes.",
            "fuentes": [],
            "chunks": 0,
            "chunks_candidatos": chunks_candidatos,
        }

    contexto = "\n\n".join(doc.page_content for doc in docs_filtrados)

    recent_history = (chat_history or [])[-history_window:]
    history_text = "\n".join(
        f"{msg.get('role', 'user')}: {msg.get('content', '')}".strip()
        for msg in recent_history
    )
    if not history_text:
        history_text = "Sin historial previo."

    prompt = f"""
Eres un asistente experto en historia de los Mundiales de Futbol.
Responde solo con el contexto recuperado.
Si la informacion no es suficiente, dilo explicitamente.
Mantén un tono amable, claro y breve.

Historial reciente:
{history_text}

Contexto:
{contexto}

Pregunta: {pregunta}
Respuesta en espanol:
""".strip()

    if llm is None:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=llm_model, temperature=0)
        logger.info("RAG LLM: usando Ollama (%s)", llm_model)
    respuesta_llm = llm.invoke(prompt)
    respuesta = respuesta_llm.content if hasattr(respuesta_llm, "content") else str(respuesta_llm)

    fuentes = [
        {
            "source": doc.metadata.get("source", "desconocido"),
            "page": doc.metadata.get("page", "N/A"),
        }
        for doc in docs_filtrados
    ]

    output = {
        "respuesta": respuesta,
        "fuentes": fuentes,
        "chunks": len(docs_filtrados),
        "chunks_candidatos": chunks_candidatos,
    }
    logger.info(
        "consumir_rag_mundiales end | candidatos=%s | filtrados=%s | respuesta=%s",
        chunks_candidatos,
        len(docs_filtrados),
        short_text(respuesta),
    )
    return output
