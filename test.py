import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client.models import Distance, VectorParams

from qdrant import QdrantVectorDBClient

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
VECTOR_SIZE = 1536
COLLECTION_NAME = "embed2"
BEER_FACTS_COUNT = 100
TOP_K = 8
WIKIPEDIA_SOURCES = {
    "en": [
        "Beer",
        "History_of_beer",
        "Brewing",
        "Lager",
        "Ale",
        "Stout",
        "Hops",
        "Oktoberfest",
        "Beer_styles",
        "Malt",
    ],
    "ru": [
        "Пиво",
        "История_пива",
        "Пивоварение",
        "Лагер",
        "Эль",
        "Хмель",
        "Стаут",
        "Октоберфест",
    ],
}

openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)


def _fetch_url(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "embed2-beer-rag/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="ignore")


def _unique_sentences(
    texts: list[str],
    min_len: int = 40,
    max_len: int = 600,
) -> list[str]:
    facts: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            fact = re.sub(r"\s+", " ", sentence).strip()
            if not (min_len <= len(fact) <= max_len):
                continue
            key = fact.lower()
            if key in seen:
                continue
            seen.add(key)
            facts.append(fact)
    return facts


def _fetch_wikipedia_facts(count: int = BEER_FACTS_COUNT) -> list[str]:
    by_lang: dict[str, list[str]] = {}
    for lang, titles in WIKIPEDIA_SOURCES.items():
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "titles": "|".join(titles),
                "format": "json",
            }
        )
        data = json.loads(
            _fetch_url(f"https://{lang}.wikipedia.org/w/api.php?{params}")
        )
        extracts = [
            page.get("extract", "")
            for page in data["query"]["pages"].values()
            if page.get("extract")
        ]
        by_lang[lang] = _unique_sentences(extracts)

    facts: list[str] = []
    seen: set[str] = set()
    lang_lists = list(by_lang.values())
    max_len = max((len(items) for items in lang_lists), default=0)

    for index in range(max_len):
        for items in lang_lists:
            if index >= len(items):
                continue
            fact = items[index]
            key = fact.lower()
            if key in seen:
                continue
            seen.add(key)
            facts.append(fact)
            if len(facts) >= count:
                return facts[:count]

    return facts[:count]


def _fetch_brewery_facts(limit: int) -> list[str]:
    facts: list[str] = []
    page = 1
    while len(facts) < limit:
        data = json.loads(
            _fetch_url(
                f"https://api.openbrewerydb.org/v1/breweries?per_page=50&page={page}"
            )
        )
        if not data:
            break
        for brewery in data:
            name = brewery.get("name", "Unknown brewery")
            brewery_type = brewery.get("brewery_type", "unknown")
            city = brewery.get("city", "unknown city")
            country = brewery.get("country", "unknown country")
            facts.append(
                f"{name} is a {brewery_type} brewery located in {city}, {country}."
            )
            if len(facts) >= limit:
                break
        page += 1
    return facts


def fetch_beer_facts(count: int = BEER_FACTS_COUNT) -> list[str]:
    facts: list[str] = []
    for source in (_fetch_wikipedia_facts, _fetch_brewery_facts):
        try:
            batch = source(count)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            print(f"Не удалось загрузить факты из {source.__name__}: {exc}")
            continue
        for fact in batch:
            if fact.lower() not in {item.lower() for item in facts}:
                facts.append(fact)
            if len(facts) >= count:
                return facts[:count]
    if len(facts) < count:
        msg = f"Собрано только {len(facts)} фактов из {count}"
        raise RuntimeError(msg)
    return facts[:count]


def ensure_collection(db: QdrantVectorDBClient) -> None:
    if db.client.collection_exists(db.collection_name):
        return
    db.client.create_collection(
        collection_name=db.collection_name,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = openai_client.embeddings.create(
        input=texts,
        model=EMBEDDING_MODEL,
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


def load_beer_facts(db: QdrantVectorDBClient, facts: list[str]) -> None:
    points_count, _ = db.get_collection_info()
    if points_count == len(facts):
        print(f"В Qdrant уже {points_count} записей, загрузка пропущена.")
        return

    if points_count > 0:
        print("Очищаем коллекцию перед загрузкой...")
        db.clear_collection()

    print(f"Создаём эмбеддинги для {len(facts)} фактов...")
    batch_size = 50
    for start in range(0, len(facts), batch_size):
        batch = facts[start : start + batch_size]
        vectors = embed_texts(batch)
        for offset, (text, vector) in enumerate(zip(batch, vectors, strict=True)):
            point_id = start + offset + 1
            db.upsert_vector(point_id, vector, {"text": text})
        print(f"Загружено {min(start + batch_size, len(facts))}/{len(facts)}")

    points_count, status = db.get_collection_info()
    print(f"Готово: {points_count} фактов в коллекции, статус {status}.")


def retrieve_context(db: QdrantVectorDBClient, question: str) -> str:
    query_vector = embed_texts([question])[0]
    results = db.search_vector(query_vector, top_k=TOP_K)
    chunks = []
    for index, result in enumerate(results, start=1):
        text = result.get("payload", {}).get("text", "")
        score = result.get("score", 0)
        if text:
            chunks.append(f"{index}. (релевантность {score:.3f}) {text}")
    return "\n".join(chunks)


def answer_question(question: str, context: str) -> str:
    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты консультант по пиву. Отвечай на русском языке, "
                    "используя только факты из контекста. "
                    "Если данных недостаточно, скажи об этом честно."
                ),
            },
            {
                "role": "user",
                "content": f"Контекст из базы знаний:\n{context}\n\nВопрос: {question}",
            },
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content or ""


def interactive_chat(db: QdrantVectorDBClient) -> None:
    print("\nИнтерактивный чат о пиве. Введите вопрос или 'выход'.")
    while True:
        try:
            question = input("\nВы: ").strip()
        except EOFError, KeyboardInterrupt:
            print("\nДо встречи!")
            break
        if not question or question.lower() in {"выход", "exit", "quit"}:
            print("До встречи!")
            break
        context = retrieve_context(db, question)
        if not context:
            print("Ассистент: В базе не найдено подходящих фактов.")
            continue
        print("\nНайдено в Qdrant:")
        print(context)
        answer = answer_question(question, context)
        print(f"\nАссистент: {answer}")


def main() -> None:
    db = QdrantVectorDBClient(collection_name=COLLECTION_NAME)
    ensure_collection(db)

    print("Загружаем факты о пиве из интернета...")
    facts = fetch_beer_facts(BEER_FACTS_COUNT)
    print(f"Получено {len(facts)} фактов.")

    load_beer_facts(db, facts)
    interactive_chat(db)


if __name__ == "__main__":
    main()
