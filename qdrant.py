class QdrantVectorDBClient:
    """
    Класс для работы с векторной базой данных Qdrant.

    Атрибуты:
        url (str): URL для подключения к Qdrant-серверу.
        collection_name (str): Название коллекции для операций.

    Методы:
        __init__(url: str, collection_name: str):
            Инициализация клиента Qdrant.

        upsert_vector(id: int, vector: list[float], payload: dict = None) -> None:
            Записывает/обновляет вектор в коллекции.
            Входные значения:
                id (int): ID точки.
                vector (list[float]): Вектор для вставки.
                payload (dict, optional): Дополнительные данные.
            Выходные значения:
                None

        get_vector(id: int) -> dict:
            Получает точку по ID.
            Входные значения:
                id (int): ID точки.
            Выходные значения:
                dict: Точка с вектором и payload.

        search_vector(vector: list[float], top_k: int = 5) -> list[dict]:
            Ищет ближайшие векторы.
            Входные значения:
                vector (list[float]): Вектор запроса.
                top_k (int): Количество ближайших соседей.
            Выходные значения:
                list[dict]: Список найденных точек.

        delete_vector(id: int) -> None:
            Удаляет точку по ID.
            Входные значения:
                id (int): ID точки.
            Выходные значения:
                None
    """

    def __init__(
        self, url: str = "http://localhost:6333", collection_name: str = "embed2"
    ):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

    def upsert_vector(self, id: int, vector: list[float], payload: dict = None):
        """
        Сохраняет или обновляет вектор в коллекции.

        :param id: ID точки.
        :param vector: Вектор (размерность должна совпадать с коллекцией).
        :param payload: Дополнительные данные (необязательно).
        """
        return self.client.upsert(
            collection_name=self.collection_name,
            points=[{"id": id, "vector": vector, "payload": payload or {}}],
        )

    def get_vector(self, id: int) -> dict:
        """
        Получение точки по ID.

        :param id: ID точки.
        :return: dict с информацией о точке.
        """
        result = self.client.retrieve(collection_name=self.collection_name, ids=[id])
        return result[0] if result else None

    def search_vector(self, vector: list[float], top_k: int = 5) -> list[dict]:
        """
        Поиск ближайших векторов.

        :param vector: Запросный вектор.
        :param top_k: Количество ближайших точек.
        :return: Список словарей точек.
        """
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=top_k,
        )
        return [point.model_dump() for point in search_result.points]

    def delete_vector(self, id: int) -> None:
        """
        Удаление точки по ID.

        :param id: ID точки.
        """
        from qdrant_client.models import PointIdsList

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=[id]),
        )

    def get_collection_info(self) -> tuple[int, str]:
        info = self.client.get_collection(self.collection_name)
        return info.points_count, info.status.name

    def clear_collection(self) -> None:
        from qdrant_client.models import PointIdsList

        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            if not points:
                break
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=[point.id for point in points]),
            )
            if offset is None:
                break


# Пример использования
if __name__ == "__main__":
    from qdrant_client.models import Distance, VectorParams

    VECTOR_SIZE = 1536

    def demo_vector(*head: float) -> list[float]:
        return list(head) + [0.0] * (VECTOR_SIZE - len(head))

    collection_name = "embed2"
    client = QdrantVectorDBClient(
        url="http://localhost:6333",
        collection_name=collection_name,
    )

    sample_vectors = [
        (2, demo_vector(0.2, 0.1, 0.4), {"name": "example1"}),
        (3, demo_vector(0.5, 0.3, 0.6), {"name": "example2"}),
    ]

    if client.client.collection_exists(collection_name):
        client.client.delete_collection(collection_name)
    client.client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    for point_id, vector, payload in sample_vectors:
        client.upsert_vector(point_id, vector, payload)

    points_count, status = client.get_collection_info()
    print("Количество векторов в коллекции:", points_count)
    print("Статус коллекции:", status)

    query_vector = demo_vector(0.25, 0.15, 0.45)
    search_results = client.search_vector(query_vector, top_k=2)
    print("Результат поиска:", search_results)

    client.clear_collection()
    points_count, status = client.get_collection_info()
    print("После очистки — количество векторов:", points_count)
    print("После очистки — статус коллекции:", status)
