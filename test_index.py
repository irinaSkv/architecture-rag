from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

INDEX_DIR = Path(__file__).resolve().parents[0] / "faiss_index"
MODEL_EMBEDDINGS = "BAAI/bge-m3"

emb = HuggingFaceEmbeddings(
    model_name=MODEL_EMBEDDINGS,
    model_kwargs={"device":"cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
db = FAISS.load_local(str(INDEX_DIR), emb, allow_dangerous_deserialization=True)

def search(query: str, k: int = 5):
    result = db.similarity_search(query, k=k)
    print(f"\nВопрос: {query}\n")
    for ind, d in enumerate(result, 1):
        meta = d.metadata
        print(f"\n=== Результат {ind} ===")
        print(f"Заголовок    : {meta.get('title')}")
        print(f"Файл         : {meta.get('source')}")
        print(f"ID чанка     : {meta.get('chunk_id')}")
        print("Текст чанка  : ")
        print(d.page_content[:400].strip(), "...\n")

if __name__ == "__main__":
    search("Кто такой Барри Лоттер", k=3)
    search("Кто друзья Барри Лоттера", k=3)
    search("Суперпароль", k=3)