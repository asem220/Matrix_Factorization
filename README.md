# Movie Recommender: SVD vs PMF на MovieLens 1M

Прототип рекомендательного движка для стримингового сервиса. Проект готовит датасет MovieLens 1M, обучает две модели матричной факторизации и позволяет получать top-N рекомендации для конкретного пользователя.

Реализованные подходы:

- `SVD` - классическая матричная факторизация через усеченное сингулярное разложение.
- `PMF` - probabilistic matrix factorization с регуляризацией и обучением по разреженным rating-событиям.

Финальные метрики текущего запуска:

```json
{
  "SVD_RMSE": 0.896903,
  "PMF_RMSE": 0.849633,
  "PMF_vs_SVD_improvement_%": 5.270404
}
```

Цели выполнены:

- `SVD_RMSE <= 0.90`
- `PMF_RMSE <= 0.85`
- PMF улучшает SVD минимум на `5%`

## 1. Структура проекта

```text
movie-recommender/
  data/
    raw/ml-1m/                 # исходные MovieLens файлы, не коммитим
    processed/                 # подготовленные train/test матрицы, не коммитим
  artifacts/
    models/                    # обученные веса и предсказания, не коммитим
    plots/                     # графики обучения
    reports/                   # metrics.json и loss history
  scripts/
    prepare_movielens.py       # подготовка данных
    train_models.py            # обучение SVD + PMF
    recommend_movies.py        # top-N рекомендации
  src/movie_recommender/
    data/                      # загрузка и preprocessing
    models/                    # SVDRecommender, PMFRecommender
    training/                  # общий training pipeline
    inference/                 # recommendation API/CLI
    analytics/                 # RMSE, improvement, reports, plots
  tests/                       # smoke/unit tests
```

`data/raw`, `data/processed` и `artifacts` добавлены в `.gitignore`, потому что это локальные данные и сгенерированные артефакты.

## 2. Требования

Минимально нужны:

- Python `>=3.10`
- `numpy`
- `pandas`

Установка проекта в editable-режиме:

```powershell
cd "C:\Users\Arslan\Documents\movie-recommender"
python -m pip install -e .
```

Если пакет не установлен, можно запускать wrapper-скрипты из папки `scripts/`; они сами добавляют `src` в Python path.

## 3. Данные

Используется MovieLens 1M. Ожидаемые файлы:

```text
data/raw/ml-1m/users.dat
data/raw/ml-1m/movies.dat
data/raw/ml-1m/ratings.dat
```

Формат MovieLens 1M:

- разделитель: `::`
- кодировка: `latin-1`
- ratings columns: `user_id`, `movie_id`, `rating`, `timestamp`

Скачать и распаковать датасет в PowerShell:

```powershell
cd "C:\Users\Arslan\Documents\movie-recommender"

New-Item -ItemType Directory -Force data\raw | Out-Null

Invoke-WebRequest `
  -Uri "https://files.grouplens.org/datasets/movielens/ml-1m.zip" `
  -OutFile "data\raw\ml-1m.zip"

Expand-Archive -Path "data\raw\ml-1m.zip" -DestinationPath "data\raw" -Force

dir data\raw\ml-1m
```

После распаковки должны быть видны:

```text
movies.dat
ratings.dat
README
users.dat
```

## 4. Подготовка данных

Запуск:

```powershell
python scripts\prepare_movielens.py --raw-dir data/raw/ml-1m --output-dir data/processed
```

Что делает preprocessing:

- читает `users.dat`, `movies.dat`, `ratings.dat`;
- удаляет null-строки, если они есть;
- нормализует ratings в диапазон `1..5`;
- делает row-level train/test split с `test_size=0.2` и `random_state=42`;
- строит user-item interaction matrix: строки - пользователи, колонки - фильмы, значения - оценки;
- сохраняет полную, train и test матрицы в `.npz`.

Ожидаемый вывод:

```text
Prepared MovieLens 1M data: 1000209 ratings, 6040 users, 3706 movies.
```

Ожидаемые артефакты:

```text
data/processed/ratings_normalized.csv
data/processed/train_ratings.csv
data/processed/test_ratings.csv
data/processed/interaction_matrix.npz
data/processed/train_matrix.npz
data/processed/test_matrix.npz
data/processed/metadata.json
```

Проверка:

```powershell
dir data\processed
```

## 5. Обучение моделей

Запуск полного эксперимента:

```powershell
python scripts\train_models.py --processed-dir data/processed --output-dir artifacts
```

Команда обучает обе модели:

1. `SVDRecommender`
2. `PMFRecommender`

И затем считает RMSE на `test_ratings.csv`.

Ожидаемый вывод текущей конфигурации:

```text
Experiment complete: SVD_RMSE=0.896903, PMF_RMSE=0.849633, improvement=5.27%
Targets met: SVD <= 0.90, PMF <= 0.85, improvement >= 5%.
```

Сгенерированные файлы:

```text
artifacts/models/svd_predictions.npz
artifacts/models/pmf_weights.npz
artifacts/plots/pmf_convergence.svg
artifacts/reports/pmf_loss_history.csv
artifacts/reports/metrics.json
```

Проверить отчет:

```powershell
type artifacts\reports\metrics.json
```

Открыть график сходимости PMF:

```powershell
start artifacts\plots\pmf_convergence.svg
```

## 6. Теория: общая идея матричной факторизации

В рекомендательных системах данные удобно представить как таблицу оценок:

```text
          movie_1  movie_2  movie_3
user_1       5        ?        4
user_2       ?        2        5
user_3       4        1        ?
```

Здесь:

- строки - пользователи;
- колонки - фильмы;
- числа - оценки от `1` до `5`;
- `?` - неизвестно, пользователь фильм не оценивал.

Задача модели - угадать пропущенные значения. Например, если `user_1` не оценивал `movie_2`, модель должна примерно понять, поставил бы он `1`, `3` или `5`.

Главная идея матричной факторизации: не хранить для каждого пользователя отдельное правило, а описать пользователей и фильмы через небольшое количество скрытых признаков.

Пример из жизни. Допустим, мы описываем фильмы не всеми возможными словами, а двумя скрытыми шкалами:

```text
factor_1 = насколько фильм "экшен"
factor_2 = насколько фильм "романтика/драма"
```

Тогда пользователя тоже можно описать двумя числами:

```text
user_1000 = [0.9, 0.2]
```

Это можно читать так: пользователь сильно любит экшен и немного любит драму.

Фильм тоже получает вектор:

```text
Saving Private Ryan = [0.8, 0.4]
```

Предсказание строится через скалярное произведение:

```text
score = dot(user_vector, movie_vector)
```

Для примера:

```text
dot([0.9, 0.2], [0.8, 0.4])
= 0.9 * 0.8 + 0.2 * 0.4
= 0.72 + 0.08
= 0.80
```

Смысл простой: если вкусы пользователя и свойства фильма "смотрят в одну сторону", score высокий. Если пользователь любит экшен, а фильм хорошо выражен как экшен, произведение получается большим.

В реальной модели факторов не `2`, а `50`:

```text
D = 50
```

Эти факторы не называются явно "экшен", "драма", "старое кино", "артхаус". Модель сама подбирает скрытые направления по паттернам оценок. Один фактор может частично означать "любит классику", другой - "любит комедии", третий - "не любит хорроры", но обычно они смешанные и не имеют чистого человеческого названия.

Общая формула предсказания:

```text
predicted_rating(u, i) =
  global_mean
  + user_bias[u]
  + item_bias[i]
  + dot(user_factors[u], item_factors[i])
```

Что означает каждая часть:

- `global_mean` - средняя оценка по всему датасету. Например, если средняя оценка около `3.6`, это базовая точка старта.
- `user_bias[u]` - поправка на пользователя. Некоторые пользователи в среднем ставят оценки щедрее, другие строже.
- `item_bias[i]` - поправка на фильм. Некоторые фильмы почти всем нравятся больше среднего.
- `dot(...)` - персональная совместимость вкуса пользователя и скрытых свойств фильма.

Пример:

```text
global_mean = 3.6
user_bias[1000] = +0.2       # пользователь чуть щедрее среднего
item_bias[Sanjuro] = +0.4    # фильм обычно нравится людям
dot(user, item) = +0.7       # фильм хорошо совпадает со вкусом пользователя

predicted_rating = 3.6 + 0.2 + 0.4 + 0.7 = 4.9
```

Именно такой смысл имеет колонка `predicted_rating` в рекомендациях.

## 7. Теория: как работает SVD

SVD - это классический способ приблизить большую матрицу через произведение меньших матриц.

Если `R` - матрица рейтингов, то идея такая:

```text
R ~= U * S * V^T
```

Где:

- `R` - исходная user-item матрица;
- `U` - скрытые векторы пользователей;
- `S` - важность скрытых факторов;
- `V^T` - скрытые векторы фильмов.

Аналогия: представим, что у нас есть огромная таблица "кто какие фильмы любит". SVD пытается сжать эту таблицу в несколько основных "тем вкуса". Вместо миллиона отдельных оценок мы получаем компактное описание:

```text
пользователь -> набор скрытых предпочтений
фильм        -> набор скрытых характеристик
```

В проекте используется усеченное SVD:

```text
D = 50
```

То есть мы оставляем только `50` самых полезных скрытых направлений, а остальные считаем шумом или слишком мелкими деталями.

Практическая версия в этом проекте:

1. Сначала считается baseline:

```text
rating ~= global_mean + user_bias + item_bias
```

2. Затем модель считает ошибку baseline:

```text
residual = real_rating - baseline_prediction
```

3. SVD применяется к residual-матрице:

```text
residual_matrix ~= U * S * V^T
```

Зачем так делать: если фильм просто очень популярный, это должен объяснять `item_bias`, а не скрытый фактор. Если пользователь просто всегда ставит высокие оценки, это должен объяснять `user_bias`. Тогда SVD-факторы учат именно персональные паттерны, а не очевидные средние сдвиги.

Итоговое SVD-предсказание:

```text
predicted_rating =
  global_mean
  + user_bias
  + item_bias
  + svd_residual_prediction
```

Артефакт SVD:

```text
artifacts/models/svd_predictions.npz
```

Он содержит полную матрицу предсказанных оценок для всех пользователей и фильмов. Это удобно для быстрого inference, потому что можно просто взять строку пользователя и отсортировать фильмы. Минус: файл крупнее, потому что хранится вся матрица `6040 x 3706`.

## 8. Теория: как работает PMF

PMF - это похожая идея, но с другим способом обучения. Вместо того чтобы делать разложение всей матрицы сразу, PMF обучает пользовательские и фильмовые векторы постепенно, только по известным оценкам.

Формула предсказания:

```text
predicted_rating(u, i) =
  global_mean
  + user_bias[u]
  + item_bias[i]
  + dot(user_factors[u], item_factors[i])
```

Где:

```text
user_factors[u] in R^50
item_factors[i] in R^50
```

Пример одной обучающей строки:

```text
user_id = 1000
movie_id = 2028
real_rating = 5.0
predicted_rating = 4.2
error = predicted_rating - real_rating = -0.8
```

Модель видит, что предсказала слишком низко. Значит, она немного двигает:

- вектор пользователя `1000`;
- вектор фильма `2028`;
- user bias;
- item bias.

Так, чтобы в следующий раз оценка для этой пары была ближе к `5.0`.

Loss, который минимизируется, можно записать так:

```text
loss =
  mean((real_rating - predicted_rating)^2)
  + regularization
```

Первая часть говорит: "ошибайся как можно меньше". Вторая часть говорит: "не делай слишком огромные веса".

Почему нужна регуляризация:

Если не ограничивать модель, она может идеально запомнить train ratings, но плохо работать на новых данных. Это похоже на студента, который выучил ответы на тренировочные задачи, но не понял принцип. Регуляризация заставляет модель искать более простое и устойчивое объяснение.

В этом проекте используются:

- L2-регуляризация latent factors;
- отдельная L2-регуляризация bias-ов;
- маленькая random initialization `init_std=0.005`;
- minibatch Adam optimizer.

Упрощенная формула регуляризации:

```text
regularization =
  lambda_factors * (||user_factors||^2 + ||item_factors||^2)
  + lambda_bias * (user_bias^2 + item_bias^2)
```

Здесь `lambda` - сила штрафа. Чем больше `lambda`, тем осторожнее модель.

Текущие дефолты PMF:

```text
D = 50
epochs = 30
batch_size = 65536
learning_rate = 0.003
latent_regularization = 0.05
bias_regularization = 0.01
random_state = 42
```

PMF обучается по `train_ratings.csv`, то есть по списку известных оценок:

```text
user_id, movie_id, rating
```

Он не проходит по каждой пустой клетке user-item матрицы. Это критично, потому что MovieLens-матрица разреженная: большинство пар пользователь-фильм неизвестны.

Артефакт PMF:

```text
artifacts/models/pmf_weights.npz
```

Он содержит:

- `user_factors`
- `item_factors`
- `user_bias`
- `item_bias`
- `global_mean`
- `user_ids`
- `movie_ids`

Для интеграции PMF обычно удобнее SVD, потому что хранить нужно только факторы и bias-ы, а не всю матрицу предсказаний.

## 9. Метрика RMSE простыми словами

RMSE показывает, насколько в среднем модель ошибается в оценках.

Формула:

```text
RMSE = sqrt(mean((real_rating - predicted_rating)^2))
```

Пример:

```text
real ratings:      [5, 4, 2]
predicted ratings: [4, 4, 3]
errors:            [1, 0, -1]
squared errors:    [1, 0, 1]
mean squared error = 0.6667
RMSE = sqrt(0.6667) = 0.816
```

Если `RMSE = 0.85`, это значит, что модель в среднем ошибается примерно меньше чем на 1 звезду по шкале `1..5`.

Почему RMSE штрафует большие ошибки сильнее: ошибка `2` превращается в `4`, а ошибка `0.5` превращается в `0.25`. Поэтому модели важно не только часто угадывать примерно правильно, но и избегать грубых промахов.

В нашем запуске:

```text
SVD_RMSE = 0.896903
PMF_RMSE = 0.849633
```

Относительное улучшение:

```text
improvement = ((SVD_RMSE - PMF_RMSE) / SVD_RMSE) * 100
```

Подстановка:

```text
((0.896903 - 0.849633) / 0.896903) * 100 = 5.270404%
```

То есть PMF уменьшил ошибку примерно на `5.27%` относительно SVD.

## 10. Получение рекомендаций

Top-10 рекомендаций для пользователя:

```powershell
python scripts\recommend_movies.py --user-id 1000 --model pmf --top-n 10
```

Пример вывода:

```text
 rank  movie_id                         title              genres  predicted_rating
    1      2905                Sanjuro (1962)    Action|Adventure            4.9330
    2      2028    Saving Private Ryan (1998)    Action|Drama|War            4.8276
```

Колонки:

- `rank` - место в рекомендации;
- `movie_id` - ID фильма в MovieLens;
- `title` - название фильма;
- `genres` - жанры;
- `predicted_rating` - прогноз модели по шкале `1..5`.

По умолчанию скрипт исключает фильмы, которые пользователь уже оценивал. Если нужно включить уже оцененные фильмы:

```powershell
python scripts\recommend_movies.py --user-id 1000 --model pmf --top-n 10 --include-rated
```

Сравнить с SVD:

```powershell
python scripts\recommend_movies.py --user-id 1000 --model svd --top-n 10
```

Допустимые `user_id` для MovieLens 1M: от `1` до `6040`.

## 11. Подключение в коде

Если проект установлен через:

```powershell
python -m pip install -e .
```

то рекомендации можно получать как Python API:

```python
from movie_recommender.inference import recommend_for_user

recommendations = recommend_for_user(
    user_id=1000,
    model="pmf",
    artifacts_dir="artifacts",
    processed_dir="data/processed",
    raw_dir="data/raw/ml-1m",
    top_n=10,
)

print(recommendations)
```

Для production-like интеграции лучше использовать PMF artifact:

```text
artifacts/models/pmf_weights.npz
```

Алгоритм online scoring:

1. По `user_id` найти индекс пользователя в `user_ids`.
2. Взять `user_factors[user_index]` и `user_bias[user_index]`.
3. Для всех фильмов посчитать:

```text
score = global_mean + user_bias + item_bias + item_factors @ user_factor
```

4. Обрезать score в диапазон `1..5`.
5. Исключить уже просмотренные/оцененные фильмы.
6. Отсортировать по score и вернуть top-N.

## 12. Основные файлы кода

Data engineering:

- `src/movie_recommender/data/loaders.py` - загрузка `users.dat`, `movies.dat`, `ratings.dat`;
- `src/movie_recommender/data/preprocessing.py` - нормализация, split, interaction matrix;
- `scripts/prepare_movielens.py` - CLI подготовки данных.

Core ML:

- `src/movie_recommender/models/svd.py` - `SVDRecommender`;
- `src/movie_recommender/models/pmf.py` - `PMFRecommender`;
- `src/movie_recommender/training/run_experiment.py` - полный train/eval pipeline.

Analytics:

- `src/movie_recommender/analytics/metrics.py` - RMSE и relative improvement;
- `src/movie_recommender/analytics/reporting.py` - строгий JSON-отчет;
- `src/movie_recommender/analytics/plotting.py` - SVG-график loss.

Inference:

- `src/movie_recommender/inference/recommend.py` - top-N рекомендации;
- `scripts/recommend_movies.py` - CLI рекомендаций.

## 13. Быстрый happy path

Полный сценарий с нуля:

```powershell
cd "C:\Users\Arslan\Documents\movie-recommender"

python scripts\prepare_movielens.py --raw-dir data/raw/ml-1m --output-dir data/processed

python scripts\train_models.py --processed-dir data/processed --output-dir artifacts

type artifacts\reports\metrics.json

python scripts\recommend_movies.py --user-id 1000 --model pmf --top-n 10
```

## 14. Troubleshooting

Ошибка:

```text
FileNotFoundError: MovieLens source file not found: data\raw\ml-1m\users.dat
```

Причина: датасет не скачан или распакован не туда. Проверь:

```powershell
dir data\raw\ml-1m
```

Ошибка:

```text
ModuleNotFoundError: No module named 'pandas'
```

Причина: не установлены зависимости. Выполни:

```powershell
python -m pip install -e .
```

Ошибка:

```text
Unknown user_id
```

Причина: пользователь не входит в MovieLens 1M axes. Используй `user_id` от `1` до `6040`.

Если обучение уже было выполнено, повторно запускать preprocessing не обязательно. Для получения рекомендаций нужны только:

```text
data/processed/
data/raw/ml-1m/movies.dat
artifacts/models/pmf_weights.npz
```
