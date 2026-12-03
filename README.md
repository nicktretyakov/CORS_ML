# CORS ML Firewall (Actix-web + Linfa DecisionTree)

Динамический CORS-фильтр на чистом Rust с использованием деревьев решений (`linfa-trees`), асинхронным логированием трафика с кольцевой ротацией и фоновым планировщиком дообучения.

## Запуск проекта

1. Скопируйте `.env.example` в `.env` и задайте свой `ADMIN_SECRET_TOKEN`:
   ```bash
   cp .env.example .env
   ```
2. Запустите сервер:
   ```bash
   cargo run --release
   ```

## Эндпоинты

- `GET /api/resource` — защищенный тестовый маршрут.
- `POST /api/resource` — защищенный тестовый маршрут.
- `POST /admin/retrain` — ручной запуск дообучения модели (доступен только с `localhost` и при наличии заголовка `X-Admin-Token`).
