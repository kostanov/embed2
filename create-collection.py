from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def main():
    # Подключаемся к нашему Docker-контейнеру
    client = QdrantClient(url="http://localhost:6333")

    # Создаем коллекцию
    client.create_collection(
        collection_name="embed2",
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    )

    print("Коллекция успешно создана!")


if __name__ == "__main__":
    main()
