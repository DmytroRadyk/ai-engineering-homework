# Домашні завдання з AI Engineering

Дмитро Радик

| Лекція | Робота |
|---|---|
| 1 | [Проєкт AI-помічника служби підтримки](01-product.md) |
| 2 | [Експеримент із налаштуваннями генерації](02-foundation-models.md) |
| 3 | [Порівняння HTTP API та Ollama](03-integration.md) |
| 4 | [Промпти для класифікації та JSON extraction](04-prompts.md) |
| 5 | [Конвеєр підготовки PDF, DOCX та HTML](05-ingestion.md) |
| 6 | [Пошук за embeddings і ключовими словами](06-retrieval.md) |

Для демонстрації відкрийте розділ «Приклад для показу» у відповідній роботі. У роботах №2, №3, №4 і №6 приклади взято з журналів вимірювань. У №1 і №5 вони ілюструють спроєктовані рішення.

Сценарії використовують стандартну бібліотеку Python 3.10+. Тестові звернення та корпус синтетичні. Команди вимірювання та журнали наведено у відповідних роботах.

Для відтворення експериментів файл [Qwen2.5-0.5B-Instruct-GGUF Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) використовується як `qwen.gguf`, а ваги [all-minilm](https://ollama.com/library/all-minilm) — як `minilm.gguf`. Файли ваг завантажуються окремо.

```bash
llama-server -m qwen.gguf --host 127.0.0.1 --port 18061 -c 2048 -t 4 --alias qwen2.5-0.5b
llama-server -m minilm.gguf --host 127.0.0.1 --port 18062 -c 1024 -t 2 --embedding --pooling mean --alias all-minilm
```

Для Ollama модель імпортується командою `ollama create qwen2.5-0.5b-homework -f Modelfile`. У вимірюванні сервер і клієнт Ollama працювали з `OLLAMA_HOST=127.0.0.1:18063`. Альтернативно можна використати адресу сервера за замовчуванням і вказати її у `--url`.
