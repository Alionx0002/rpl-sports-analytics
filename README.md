# Аналитика матчей РПЛ

Проект строит обновляемую таблицу матчей, сводку команд и базовую прогнозную модель.

Скрипт принимает официальный CSV/JSON или локально сохранённый HTML. Прямая автоматическая загрузка сайта не включена: официальный сайт РПЛ ограничивает автоматизированное извлечение данных без разрешения.

## Запуск

```bash
cd rpl_sports_analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python rpl_analytics.py --input data/matches_example.csv --out output
```

Минимальные колонки CSV: `date,round,home_team,away_team,home_goals,away_goals,status`.

Пустые `home_goals` и `away_goals` обозначают будущий матч. Для него модель создаёт прогноз.

## Результаты

Скрипт создаёт очищенные матчи, таблицу команд, форму за последние пять матчей, прогнозы, метрики модели и график очков.
