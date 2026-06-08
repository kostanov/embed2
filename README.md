# embed2

RAG-приложение на Python: факты о пиве загружаются в векторную БД **Qdrant**, а ответы на вопросы пользователя формируются моделью **gpt-4o-mini** на основе семантического поиска по базе знаний.

## Что сделано в проекте

- **Qdrant в Docker** — локальный сервер векторной БД с персистентным хранилищем.
- **`qdrant.py`** — класс `QdrantVectorDBClient` для upsert, поиска, чтения, удаления точек и очистки коллекции.
- **`create-collection.py`** — создание коллекции `embed2` с размерностью векторов 1536 (модель `text-embedding-3-small`).
- **`test.py`** — основное приложение:
  - загрузка 100 фактов о пиве из Wikipedia (en/ru) и openbrewerydb;
  - создание эмбеддингов через OpenAI;
  - сохранение векторов и текстов в Qdrant;
  - интерактивный чат: поиск релевантных фактов → вывод найденного контекста → ответ LLM.
- **Инструменты разработки** — `ruff` (линтинг и форматирование), `just` (команды проекта).

## Архитектура

```mermaid
flowchart LR
    User[Пользователь] --> Test[test.py]
    Test --> Wiki[Wikipedia / openbrewerydb]
    Test --> OpenAI_Embed[OpenAI embeddings]
    OpenAI_Embed --> Qdrant[(Qdrant)]
    Test --> Qdrant
    Test --> OpenAI_Chat[gpt-4o-mini]
    Qdrant --> Test
    OpenAI_Chat --> User
```

1. При первом запуске собираются факты из интернета и сохраняются в Qdrant как векторы + payload с текстом.
2. На каждый вопрос пользователя строится эмбеддинг запроса.
3. Qdrant возвращает top-8 ближайших фактов.
4. Найденный контекст выводится в терминал и передаётся в `gpt-4o-mini` для формирования ответа.

## Структура проекта

```
embed2/
├── create-collection.py   # создание коллекции embed2 в Qdrant
├── qdrant.py                # клиент Qdrant + демо-скрипт
├── test.py                  # загрузка фактов и RAG-чат
├── docker-compose.yml       # Qdrant в Docker
├── justfile                 # команды проекта
├── pyproject.toml           # зависимости и настройки ruff
├── uv.lock
├── .env.example             # шаблон переменных окружения
├── docs/
│   └── screenshots/         # скриншоты для README
│       ├── setup.png
│       └── chat.png
└── storage/                 # данные Qdrant (создаётся автоматически)
```

## Требования

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) — управление зависимостями
- [Docker](https://www.docker.com/) — для Qdrant
- [just](https://github.com/casey/just) — команды проекта (опционально)
- API-ключ OpenAI

## Установка

```bash
git clone <url-репозитория>
cd embed2

# виртуальное окружение и зависимости
uv sync
```

## Настройка

Скопируйте шаблон переменных окружения и укажите API-ключ:

```bash
cp .env.example .env
```

Отредактируйте `.env`:

| Переменная        | Описание                                      | Обязательно |
|-------------------|-----------------------------------------------|-------------|
| `OPENAI_API_KEY`  | Ключ API OpenAI                               | Да          |
| `OPENAI_BASE_URL` | URL API (для прокси или совместимых сервисов) | Нет         |

По умолчанию Qdrant доступен по адресу `http://localhost:6333`, коллекция — `embed2`.

## Запуск

### 1. Поднять Qdrant

```bash
just qdrant
# или
docker compose up -d
```

### 2. (Опционально) Создать коллекцию вручную

Коллекция создаётся автоматически при запуске `test.py`, но при необходимости:

```bash
uv run python create-collection.py
```

### 3. Запустить RAG-чат

```bash
just test
# или
uv run python test.py
```

При первом запуске загружаются 100 фактов и создаются эмбеддинги (занимает 1–2 минуты). При повторном запуске, если в коллекции уже 100 записей, загрузка пропускается.

Для выхода из чата введите `выход`, `exit`, `quit` или пустую строку.

## Скриншоты

### Запуск Qdrant и загрузка фактов

![Запуск Qdrant и загрузка фактов в базу](docs/screenshots/setup.png)

### Интерактивный чат с поиском в Qdrant

![RAG-чат: найденные факты и ответ ассистента](docs/screenshots/chat.png)

## Команды just

```bash
just           # список команд
just qdrant    # запуск Qdrant в Docker
just test      # RAG-чат о пиве
just lint      # проверка кода
just fix       # автоисправление ruff
just format    # форматирование кода
```

## Демо qdrant.py

Отдельный пример работы с клиентом Qdrant (вставка, поиск, очистка):

```bash
uv run python qdrant.py
```

## Стек

| Компонент   | Технология                    |
|-------------|-------------------------------|
| Векторная БД | Qdrant                       |
| Эмбеддинги  | OpenAI `text-embedding-3-small` |
| Чат         | OpenAI `gpt-4o-mini`          |
| Клиент API  | `openai`, `qdrant-client`     |
| Линтер      | `ruff`                        |
