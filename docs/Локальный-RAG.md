# Локальная RAG-система: установка и запуск

## Выбранная конфигурация

- Разрешённый корпус: только `учебники/5eb6e10c5b_himija_8_klass_o_s_gabrieljan_2025_g.pdf`.
- Embeddings: локальная `intfloat/multilingual-e5-base`, 768 измерений, cosine.
- Хранилище: Qdrant embedded/persistent в `.local-data/qdrant`; Docker и открытый Qdrant-порт не нужны.
- Поиск: dense Qdrant + BM25 по локальным текстам точек, объединение Reciprocal Rank Fusion (RRF) с весами dense×4 / BM25×1 (k=60), расширение запроса по RDF-онтологии, локальный cross-encoder reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- Нормализация: очистка OCR-текста (переносы слов, шум, типичные ошибки формул), канонизация формул, лемматизация и стоп-слова для BM25, исправление опечаток по словарю индекса.
- Чанкинг: разбиение по абзацам/заголовкам с метаданными `heading` и `chunk_type` (`definition`, `formula`, `text`), версия chunker v2.
- Онтология: URI из `учебники/химия2.ttl` сопоставляются с фрагментами через `rdflib` и записываются в payload `ontology_uris`; неизвестные URI отклоняются валидатором.
- Генерация: основная в веб-приложении — выбранная администратором бесплатная внешняя LLM через OpenAI-совместимый endpoint (по умолчанию DeepSeek V4.1 Flash 1214 Free через OpenCode Console, `https://opencode.ai/inference/openai/v1`); пользователь подтвердил отправку до пяти фрагментов и проверенных цитат внешнему API. Бесплатные модели OpenCode доступны только внутри OpenCode: внешний HTTP API с API-ключом возвращает HTTP 429, платные модели требуют баланс (402) или подписку Go (403). Поэтому при установленном и авторизованном OpenCode CLI приложение автоматически использует локальный мост `OpenCodeCLIClient` через ограниченного агента `.opencode/agents/rag_answer.md` (инструменты запрещены, кроме безопасного `read` в пустом `.local-data/opencode_bridge/empty/**`). Если внешняя LLM не настроена, недоступна или вернула ошибку/таймаут/невалидный JSON, веб-путь не загружает локальную Qwen и детерминированно собирает ответ из проверенных цитат (`backend = "deterministic"`, `fallback = true`). Локальная Qwen2.5-1.5B-Instruct GGUF Q4_K_M через `llama-cpp-python` на CPU остаётся для CLI и оценки; для локального бенчмарка предусмотрен профиль `--model 3b` (Qwen2.5-3B-Instruct Q4_K_M, требует больше RAM).
- OCR: локальный Tesseract 5, языки rus+eng, 300 DPI, psm 3; применяется к страницам без текстового слоя.
- В LLM prompt кодом включается не более пяти результатов retrieval (после reranker и проверенных wiki-карточек); ограничение проверяется до генерации. Цитаты-доказательства отбираются детерминированно (`select_evidence_quotes`): приоритет у проверенной wiki-карточки, иначе выбираются точные предложения фрагментов, покрывающие все упомянутые в вопросе вещества/группы и формулы из онтологии; общие слова задания («написать», «формула», «реакция», «уравнение» и т. п.) исключаются из доказательных совпадений, а соединение может покрывать составляющие его элементы (bridge: например, NaCl покрывает натрий и хлор). Есть нечёткое совпадение опечаток и проверка подстроки; разбиение на предложения не рвёт сокращения вроде «рис. 56» и «стр. 73». В LLM передаются до трёх цитат и до пяти фрагментов в виде коротких релевантных выдержек (`MAX_EXCERPT_CHARS = 600`, `MAX_EXCERPT_SENTENCES = 3`) с заголовками `страница`/`тип`, wiki-карточка ставится последней. Для конкретных веществ фрагменты и предложения с конкурирующим похожим термином (например, «сернистая» при вопросе о «серной» кислоте) исключаются из доказательств и prompt. Qwen или выбранная внешняя LLM формирует один структурированный JSON (`status`, `definition`, `answer`, `explanation`, `pages`), страницы проверяются по контексту, а итоговые страницы-источники формируются кодом только из проверенных цитат; при невалидном JSON, несуществующих страницах или ошибке/таймауте внешней LLM после повтора используется детерминированный ответ из проверенных цитат; при недостатке подтверждений или низкой dense-оценке (`MIN_DENSE_SCORE = 0.70`) возвращается отказ без строки источников.
- Нейросимвольный пилот `scripts/chemical_reasoning.py` детерминированно уравнивает одну явно заданную реакцию и печатает проверку атомов, только если retrieval подтверждает ту же схему; используются цитата закона сохранения массы (с. 51) и точная цитата уравнения. Этот путь не вызывает LLM; неоднозначные и неподтверждённые реакции отклоняются. Сложные отладочные запросы: `tests/data/neurosymbolic_questions.json`, описание и тестовая команда — в [нейросимвольном пилоте](Нейросимвольный-пилот.md).
- Wiki/provenance: черновики создаются из активного индекса и содержат проверяемую цитату, страницы, URI онтологии, связи и снимок происхождения; в контекст RAG попадают только карточки со статусом `verified`, прошедшие проверку администратора (`data/wiki_cards.json`, `scripts/wiki.py`, `scripts/wiki_admin.py`). При запросе карточки с устаревшим снимком происхождения (несовпадающий `ontology_sha256` или `quote_sha256`) скрываются из RAG до перепроверки администратором (`wiki_admin.py recheck`).
- Онтология и аудит: правка `учебники/химия2.ttl` выполняется только после Turtle-валидации, с сохранением предыдущей версии, историей и откатом (`scripts/ontology_admin.py`); действия редакторов и администраторов пишутся в JSONL-аудит.
- Веб-интерфейс: локальное приложение `scripts/web_app.py` на `http.server` + Jinja2 (`templates/`, `static/`) с чатом, админ-панелью, ролями `student`/`editor`/`admin`, фоновыми задачами и защитой CSRF.
- После валидного ответа добавляется детерминированная строка источников только с проверенными страницами переданных фрагментов.
- Внешняя генерация (вариант А, подтверждён пользователем): только выбранная администратором бесплатная LLM из списка на `/admin/llm` (по умолчанию DeepSeek V4.1 Flash 1214 Free, OpenCode Console) или своя OpenAI-совместимая модель/endpoint. Ключ хранится в игнорируемом `.local-data/external_llm.json` или переменных окружения `CHEM_EXTERNAL_LLM_*`/`OPENCODE_API_KEY`, не показывается полностью и не пишется в логи/аудит. Для бесплатных моделей OpenCode с установленным OpenCode CLI используется локальный мост (модель вызывается внутри OpenCode; API-ключ остаётся в настройках, но не отправляется бесплатной моделью наружу). Интернет также нужен для установки Python-пакетов и однократной загрузки локальных весов; retrieval, embeddings, BM25, reranker, Qdrant и онтология остаются локальными.

Локальный веб-интерфейс реализован как самостоятельное приложение, поскольку исходников существующего сайта в проекте не было; он использует тот же локальный RAG-конвейер. Для генерации ответа он обращается только к настроенной внешней LLM, а если она не настроена или не ответила — к детерминированному ответу из проверенных цитат; локальная Qwen в веб-пути не загружается (она остаётся для CLI и оценки). Qwen 1.5B выбрана с учётом CPU и 8 ГБ RAM; квантизация уменьшает требования к памяти, но возможны ошибки и упрощённые объяснения. Профиль 3B на машине с 8 ГБ RAM требует осторожности: в CLI E5 и reranker выгружаются перед загрузкой локальной LLM, но запас памяти остаётся небольшим. Проверяйте ответы по ссылкам на страницы учебника.

## Установка на Windows

Запускайте команды в PowerShell из корня проекта. Требуется Python 3.12 x64. Окружение `.venv-e5` уже содержит E5; дополните его зависимостями приложения:

```powershell
.\.venv-e5\Scripts\python.exe -m pip install -r requirements-local-rag.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Скачайте зафиксированную Qwen GGUF-модель в игнорируемый Git каталог. `huggingface_hub` установлен как зависимость E5 и умеет возобновлять скачивание:

```powershell
New-Item -ItemType Directory -Force .local-models | Out-Null
.\.venv-e5\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct-GGUF', filename='qwen2.5-1.5b-instruct-q4_k_m.gguf', revision='91cad51170dc346986eccefdc2dd33a9da36ead9', local_dir='.local-models'))"
```

Файл модели — 1,117,320,736 байт (около 1.04 ГиБ), SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. Скрипт проверяет точный размер и SHA-256 перед генерацией. Для бенчмарка можно отдельно скачать 3B-профиль (2,104,932,768 байт, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`):

```powershell
.\.venv-e5\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='Qwen/Qwen2.5-3B-Instruct-GGUF', filename='qwen2.5-3b-instruct-q4_k_m.gguf', revision='7dabda4d13d513e3e842b20f0d435c732f172cbe', local_dir='.local-models'))"
```

Для локального reranker один раз загрузите закреплённую ревизию в кэш Hugging Face (во время вопросов скрипт использует только локальные файлы):

```powershell
.\.venv-e5\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', revision='1427fd652930e4ba29e8149678df786c240d8825', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model']))"
```

E5 и reranker загружаются из локального Hugging Face cache с закреплёнными ревизиями; если кэш недоступен, сначала выполните инструкцию в [Локальной E5](Локальная-E5.md).

В выбранном PDF 176 страниц-сканов без встроенного текста, поэтому для работы индекса требуется Tesseract и языковые данные. Ниже установщик Tesseract 5.5.3 проверяется по закреплённому SHA-256 и ставится в пользовательский каталог проекта:

```powershell
New-Item -ItemType Directory -Force .local-runtime | Out-Null
$installer = Join-Path (Get-Location) '.local-runtime\tesseract-setup.exe'
curl.exe -L --fail --retry 3 -o $installer 'https://github.com/tesseract-ocr/tesseract/releases/download/5.5.3/tesseract-ocr-w64-setup-5.5.3.20260724.exe'
$expected = 'bee9e3434bd94fd65387d9be28cd467a41f61b1275383b55b0f59a1331270ae4'
if ((Get-FileHash $installer -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Tesseract installer checksum mismatch' }
$target = Join-Path (Get-Location) '.local-runtime\tesseract'
Start-Process -FilePath $installer -ArgumentList @('/S',"/D=$target") -Wait
New-Item -ItemType Directory -Force "$target\tessdata" | Out-Null
curl.exe -L --fail --retry 3 -o "$target\tessdata\rus.traineddata" 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata'
curl.exe -L --fail --retry 3 -o "$target\tessdata\eng.traineddata" 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata'
```

Этот setup устанавливает runtime под `.local-runtime`, не в системный каталог; перед установкой SHA-256 проверяется по GitHub release metadata. Не запускайте неофициальные установщики. После загрузки весов E5 и Qwen, языковых данных OCR и установки пакетов runtime работает с локальными файлами.

## Индексация и вопрос

```powershell
.\.venv-e5\Scripts\python.exe scripts\local_rag.py index
.\.venv-e5\Scripts\python.exe scripts\local_rag.py ask "Что такое атом?"
```

`index` обрабатывает только конкретный allowlisted PDF, запускает OCR для страниц без текстового слоя, очищает и нормализует текст и формулы, сохраняет страницы, SHA-256 исходника, стабильные ID фрагментов, заголовки/типы, URI онтологии и сигнатуры индекса (включая версию Tesseract и хеши языковых данных). OCR выполняется на CPU (300 DPI, psm 3); пустые после OCR страницы перечисляются в отчёте. Повторный запуск с тем же источником и настройками проверяет активную коллекцию и завершается без OCR, если она уже актуальна. При изменении PDF, OCR, нормализации, chunking или конфигурации без `--rebuild` индексация остановится с требованием переиндексации (тихая миграция старых фрагментов отключена):

```powershell
.\.venv-e5\Scripts\python.exe scripts\local_rag.py index --rebuild
```

При переиндексации создаётся новая версионная коллекция, проверяются её размерность, `Cosine`, количество точек, payload и векторы, и только затем атомарно переключается манифест `.local-data/active_collection.json`. Старая рабочая коллекция удаляется только после успешного переключения; при ошибке новая коллекция удаляется, а старая остаётся активной.

Каталог `.local-data/` содержит базу Qdrant, манифест активной коллекции и локальные настройки внешней LLM (`external_llm.json`), исключён из Git; не удаляйте его, если нужно сохранить индекс/настройки. Вопрос загружается через локальную E5, dense и BM25 (с лемматизацией, нормализацией формул, исправлением опечаток и расширением по онтологии) ранжируют кандидатов, RRF объединяет результаты, локальный reranker переупорядочивает top-30 в CLI/оценке и top-15 в веб-пути; для контекста отбирается не более пяти фрагментов (включая максимум одну проверенную wiki-карточку). CLI показывает страницы, типы и оценки, детерминированно отбирает проверяемые цитаты, затем запускает локальную Qwen для одного структурированного ответа по цитатам и коротким выдержкам, проверяет JSON и печатает ответ; веб-приложение по умолчанию отправляет те же проверенные цитаты и до пяти выдержек выбранной внешней LLM, а при её ошибке/таймауте/невалидном JSON использует детерминированный ответ из цитат. При недостатке подтверждений выводится отказ без строки источников.

## Wiki и происхождение

Карточки хранятся в `data/wiki_cards.json`. Кроме обязательных `source_pages`, дословной `quote`, `ontology_uris`, `verified_by`, `verified_at`, поддерживаются `topic`, `examples`, `relations`, `ontology_links` и снимок `provenance` (SHA-256 PDF, онтологии, коллекции/index signature и цитаты). Карточка попадает в контекст только при статусе `verified`, совпадении названия/синонима и актуальном снимке происхождения (`ontology_sha256` и `quote_sha256`); её цитата должна быть подстрокой проиндексированного текста на указанной странице. Устаревшие карточки скрываются из RAG и требуют `recheck`.

```powershell
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py list
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py validate --strict
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py stale --json
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py draft --term "Кислород" --by "editor"
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py verify atom --by "editor"
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py recheck atom --by "editor"
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py unpublish atom --by "editor" --reason "на сверку"
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py audit --limit 30
```

`draft` выбирает детерминированное предложение с термином из активного индекса и отказывается перезаписывать проверенную карточку без `--replace`. `verify` проверяет схему, URI онтологии и цитату по активному индексу, записывает снимок происхождения и аудит. Изменение содержимого проверенной карточки возвращает её в `draft`. `stale`/`validate --strict` сообщают об изменении PDF, индекса или онтологии, отсутствии происхождения связи и неизвестных URI; `recheck` обновляет снимок после подтверждения цитаты. Аудит хранится в `data/wiki_audit.jsonl`.

Онтология версионируется отдельно:

```powershell
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py validate
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py history
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py snapshot --by "admin" --note "Перед правкой"
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py save new.ttl --by "admin" --note "Правка"
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py restore <version_id> --by "admin"
```

Версии лежат в `data/ontology_versions/`, аудит — в `data/ontology_audit.jsonl`. Невалидный Turtle отклоняется без изменения `учебники/химия2.ttl`; перед сохранением предыдущая версия автоматически попадает в историю. Текущая исходная версия зафиксирована снимком `20261222T074301Z-26ce134a6c21`; четыре проверенные wiki-карточки перепроверены и имеют актуальные снимки происхождения.

## Веб-интерфейс (этапы 4–5)

Запуск локального сервера (по умолчанию только loopback):

```powershell
.\.venv-e5\Scripts\python.exe scripts\web_app.py --host 127.0.0.1 --port 8000
```

Пользователи создаются локально; пароли вводятся скрыто и хранятся только как PBKDF2-хеши в игнорируемом Git файле `.local-data/users.json`. Секрет подписи сессий — `.local-data/web_secret.key`:

```powershell
.\.venv-e5\Scripts\python.exe scripts\auth.py add-user admin --role admin
.\.venv-e5\Scripts\python.exe scripts\auth.py add-user editor --role editor
.\.venv-e5\Scripts\python.exe scripts\auth.py add-user student --role student
.\.venv-e5\Scripts\python.exe scripts\auth.py list-users
```

При вводе пароля символы не отображаются — это штатное скрытое чтение. Если терминал не поддерживает скрытый ввод или ввод не принимается, используйте `--visible-password` (пароль будет виден при наборе) либо разовый `--password "<пароль>"` (пароль попадёт в историю команд):

```powershell
.\.venv-e5\Scripts\python.exe scripts\auth.py add-user admin --role admin --visible-password
```

Роли и маршруты:

- `/` — чат ученика: вопрос, ход выполнения, структурированный ответ, цитаты, страницы-источники и связанные URI онтологии. Запрос идёт в `POST /api/ask` с CSRF-токеном. Все ссылки на страницы учебника ведут на `/textbook/page/<n>` (HTML с изображением страницы и навигацией), ссылки на понятия онтологии — на `/ontology?uri=...` (публичная карточка понятия со связями RDF).
- `/login`, `/logout` — вход и выход; сессия в HttpOnly/SameSite=Lax cookie, подписанной HMAC.
- `/admin` — панель статуса (источник, Qdrant, онтология, wiki, устаревшие ссылки, последние задачи и ошибки); доступна ролям `editor` и `admin`.
- `/admin/materials` — только `admin`: метаданные и SHA-256 разрешённого PDF, загрузка его новой версии с резервной копией в `.local-data/backups/`, запуск полной переиндексации в фоне. Загрузка других PDF отклоняется по имени и сигнатуре `%PDF`.
- `/admin/wiki` — `editor`/`admin`: создание черновика по термину, редактирование, публикация, снятие с публикации и перепроверка; все действия пишутся в `data/wiki_audit.jsonl`.
- `/admin/ontology` — только `admin`: просмотр понятий и RDF-связей (`rdflib`), редактирование Turtle с валидацией, история версий, откат и аудит.
- `/admin/llm` — только `admin`: выбор бесплатной внешней LLM из списка (по умолчанию DeepSeek V4.1 Flash 1214 Free через OpenCode Console), своя модель/endpoint, сохранение API-ключа без показа полного значения, таймаут 5–60 с (по умолчанию 12) и проверка соединения (`POST /admin/llm`, `POST /admin/llm/test`); действия пишутся в аудит без ключа. Для бесплатной модели OpenCode при наличии OpenCode CLI страница показывает канал «OpenCode CLI» и предупреждение с подсказками, если мост недоступен (нужны OpenCode CLI, подписка Go/баланс или другой провайдер).
- `/admin/jobs` и `/admin/jobs/<id>` — статус фоновых задач и потоковый вывод; страница обновляет активные задачи опросом JSON.
- `/admin/audit` — сводный журнал wiki, онтологии и административных действий (`data/admin_audit.jsonl`).
- `/healthz` — проверка доступности сервера.

При ошибках чата или фоновых задач технические сведения пишутся в `.local-data/error_log.jsonl` (без полного текста вопроса/PDF и API-ключей) и показываются в админ-панели. Интерфейс адаптирован под мобильные экраны, имеет skip-link, видимый фокус, подписи полей, `aria-live` для статусов и не использует внешние CDN. Административные POST-запросы защищены CSRF-токеном; при нехватке прав возвращается 403.

Веб-путь варианта А кэширует E5 и reranker в процессе и предзагружает их при старте сервера (`--no-warmup` отключает предзагрузку), а также реранжирует 15 кандидатов вместо 30, чтобы укладываться в цель не более 20 секунд на ответ. Внешняя LLM получает вопрос, до пяти фрагментов и проверенные цитаты; её запрос ограничен общим дедлайном (по умолчанию 12 с), при ошибке/таймауте/невалидном JSON используется детерминированный ответ из проверенных цитат (`backend = "deterministic"`, `fallback = true`, попытка сохраняется в `llm_backend`). Локальная Qwen в веб-пути не загружается, поэтому недоступность внешней LLM не добавляет минут ожидания. Фактическое время ответа зависит от выбранного провайдера, сети и API-ключа. Для бесплатных моделей OpenCode запрос проходит через локальный OpenCode CLI-мост (обычно +2–4 с на вызов); при холодном старте сервера E5/reranker предзагружаются один раз, а тёплый ответ укладывается в цель не более 20 секунд.

## Проверки

Проверить синтаксис, зависимости и unit-тесты:

```powershell
.\.venv-e5\Scripts\python.exe -m py_compile scripts\local_rag.py scripts\external_llm.py scripts\eval_retrieval.py scripts\eval_answers.py scripts\text_processing.py scripts\ontology.py scripts\ontology_admin.py scripts\wiki.py scripts\wiki_admin.py scripts\auth.py scripts\jobs.py scripts\web_app.py
.\.venv-e5\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-e5\Scripts\python.exe -c "import pymupdf, qdrant_client, rank_bm25, llama_cpp, pymorphy3, rdflib, jinja2, httpx; print('Local RAG dependencies OK')"
```

Для запроса проверять строку `Retrieved context items sent to local LLM` — она не должна превышать 5. Сверяйте сформированный ответ и страницы с учебником: retrieval/generation smoke-test не заменяет экспертную оценку фактической точности. Проверка baseline поиска после изменений поиска, wiki и онтологии:

```powershell
.\.venv-e5\Scripts\python.exe scripts\eval_retrieval.py --check-baseline
.\.venv-e5\Scripts\python.exe scripts\wiki_admin.py validate --strict
.\.venv-e5\Scripts\python.exe scripts\ontology_admin.py validate
```

Оценка качества ответов (локальная модель, набор `tests/data/rag_answer_questions.json`; для быстрой проверки используйте `--limit` или `--ids`, для сравнения модели — `--model 3b`). Ошибка на отдельном вопросе (retrieval или генерация) не прерывает весь прогон: вопрос помечается как проваленный с текстом ошибки, остальные проверяются, а проблемные можно затем перепроверить отдельно через `--ids`. По решению пользователя проверки изменений выполняются по сокращённой программе, полный прогон — только по отдельному запросу; для сокращённого прогона можно указать отдельный `--report`, чтобы не перезаписывать полный отчёт:

```powershell
.\.venv-e5\Scripts\python.exe scripts\eval_answers.py --limit 5
.\.venv-e5\Scripts\python.exe scripts\eval_answers.py --check-baseline
.\.venv-e5\Scripts\python.exe scripts\eval_answers.py --ids a07,a11 --report .local-data\eval_subset.md
```

Первый исторический smoke-test (до перехода на лимит 5 и улучшения retrieval) по вопросу «Что запрещено делать при работе в химической лаборатории?» прошёл: retrieval выбрал 3 фрагмента (2 со стр. 20, 1 со стр. 174), ответ модели — «В химической лаборатории запрещено пробовать на вкус вещества.» Это единичная проверка, а не оценка общей точности системы. Актуальные результаты прогонов и замеры после обновления сохраняются в `docs/Результаты-сравнения-поиска.md` и `docs/Результаты-оценки-ответов.md`.

## Ресурсы и границы

- Ранее измеренный peak RSS E5 smoke-test — около 1.63 ГиБ; он использовал синтетические строки и не включал Qdrant.
- GGUF весит около 1.04 ГиБ на диске; измеренный peak RSS процесса в end-to-end запросе «Что такое атом?» (лимит 5 фрагментов, reranker, проверенная wiki-карточка и детерминированный отбор цитат) — 2741 МиБ. Retrieval занял 24.9 с, генерация — 81.3 с (включая загрузку GGUF в CLI), суммарно около 106 с. Это не общий peak ОС и не показатель параллельной нагрузки сайта/Qdrant.
- Переиндексация всех 176 страниц заняла 975.5 с (около 16 минут): OCR 300 DPI — основная часть, E5 — около 3 минут; записано 348 фрагментов, peak RSS индексации — 809 МиБ. Повторная переиндексация после исправлений OCR (нормализация v2, 2026-12-22) заняла 824.1 с (~13.7 мин), активная коллекция — `chemistry_grade8_e37c832064de`, 348 фрагментов, RSS индексации — 532 МиБ.
- OCR, индексация и генерация выполняются на CPU; точность распознавания формул нужно сверять с изображением страницы.
- Для точечных OCR-ошибок действует нормализация v3: вариант `МаОН`/`NaОН` приводится к `NaOH`, уравнение горения фосфора на с. 51, которое Tesseract пропускает в разметке страницы, восстанавливается по проверенному изображению страницы и соседнему тексту (`4P + 5O2 = 2P2O5`), а уравнение горения водорода на с. 73 (`2H2 + O2 = 2H2O`, OCR-мусор `2H» + O2 = 2H,0`) нормализуется тем же способом. Каждое такое правило привязано к контексту и покрыто unit-тестом; после изменения правил нужна переиндексация с `--rebuild`. Переиндексация v3 заняла 859.2 с, активная коллекция — `chemistry_grade8_8d2af059dcc1`, 348 фрагментов.
- Вопрос и до пяти выбранных фрагментов с проверенными цитатами могут отправляться выбранной администратором внешней LLM; retrieval и остальные данные остаются локальными. Не включайте логи полного контекста или API-ключи в общие отчёты.
- PDF может содержать OCR-ошибки; не считать найденный текст достоверным без сверки оригинальной страницы.
