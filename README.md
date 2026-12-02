# Practice 3 — Визуомоторный Behavior Cloning (Franka Panda, PandaPickCube)

Стартовый репозиторий третьей практики курса Physical AI. Вы пройдёте полный
пайплайн **Behavior Cloning (BC)**: от сбора видео/action-демонстраций опорной
политикой до обучения визуомоторной модели (изображение → действие) и её
rollout-оценки.

Робот — **Franka Emika Panda** (модель из [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
Apache 2.0). Задача — pick-and-place: поднять куб и доставить его в целевую зону.
Наблюдение BC-модели — RGB-кадр **84×84** с камеры на гриппере.

## Требования

- Docker (Desktop на macOS/Windows или Engine на Linux).
- Для обучения BC желательна NVIDIA GPU; без неё — Google Colab (см. ниже).
- Место под Docker-образ, датасеты (`dataset/`) и логи (`logs/`).

## Быстрый старт

```bash
git clone https://github.com/Yandex-Practicum/ap-physiclaai-3
cd ap-physiclaai-3
./scripts/run_container.sh          # соберёт образ и откроет shell в /workspace
```

Скрипт собирает образ и открывает shell в `/workspace`. Флаги: `--gpu`, `--rebuild`, `--restart`.

Внутри контейнера доступны:
- **noVNC** (графический рабочий стол с MuJoCo): http://localhost:6080/vnc.html
- **TensorBoard** (графики обучения): http://localhost:6006

Остановить/удалить контейнер: `./scripts/kill_container.sh`.

## Где запускать

Для обучения BC нужна **GPU** — обучение визуомоторной модели (ResNet-энкодер) на CPU непрактично.

| Вариант | Симуляция (teleop, сбор, инференс) | Обучение BC |
|---|---|---|
| **Локальная NVIDIA GPU** | в контейнере | в контейнере (`train_bc.py`) |
| **Без локальной GPU** | контейнер локально для teleop/просмотра | в Google Colab (`train_bc.ipynb`) |

## Пайплайн и команды по урокам

```
checkpoints/rl_expert.pt                  # опорная политика (privileged state)
        │
        ▼
collect_data.py                            # Урок 4: автоматический сбор демонстраций
        │
        ▼
dataset/{train_1k, train_10k, eval}/      # LeRobot v3: Parquet + MP4 + meta
        │
        ▼
train_bc.py  ──►  logs/<exp>/             # Урок 5: обучение BC, TensorBoard + checkpoints/{best,last}.pt
        │
        ▼
inference.py  ──►  Success Rate           # Урок 6: rollout-оценка
```

```bash
# Урок 3 — ручной эпизод в формате NPZ
python3 teleop.py --save_dir dataset/manual

# Урок 4 — автоматический сбор датасетов
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 \
    --save_dir dataset/train_1k --only_success --seed 42 --format lerobot
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 \
    --save_dir dataset/eval --only_success --seed 100 --format lerobot

# train_10k — берётся готовым (см. ниже) или собирается самостоятельно:
# python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 10000 \
#     --save_dir dataset/train_10k --only_success --seed 43 --format lerobot

# Урок 5 — обучение BC (чекпоинты → logs/bc_1k/checkpoints/, логи → logs/bc_1k/)
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval \
    --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
tensorboard --logdir logs/ --bind_all --port 6006

# Урок 6 — rollout-оценка
python3 inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

### Готовый датасет train_10k

Готовый датасет train_10k можно скачать по этой ссылке: https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ

Если ссылка недоступна (или хотите собрать самостоятельно):

```bash
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 10000 \
    --save_dir dataset/train_10k --only_success --seed 43 --format lerobot
```

Опционально — скачать все готовые датасеты и чекпоинты разом:

```bash
python3 scripts/download_artifacts.py --datasets train_1k train_10k eval --checkpoints bc_1k bc_10k
```

### Обучение на Google Colab (без локальной GPU)

Если локальной видеокарты нет: соберите датасеты в Docker, а обучение BC выполните на
GPU в Colab — откройте [`train_bc.ipynb`](train_bc.ipynb) (Colab → GPU runtime). Ноутбук
клонирует проект, ставит зависимости, обучает `bc_1k`/`bc_10k`, показывает TensorBoard,
прогоняет rollout и даёт скачать чекпоинты.

### Подготовка артефактов (для авторов курса)

Чтобы раздавать готовые данные/модели, залейте их в облако:

```bash
python3 scripts/prepare_artifacts.py --datasets train_1k train_10k eval \
    --checkpoints bc_1k bc_10k --gcs gs://<бакет>/artifacts
# скрипт упакует всё в ./artifacts_upload/ и напечатает команды gsutil для заливки
```

Студенты затем задают `ARTIFACTS_URL` — структура папок
в облаке совпадает с тем, что ожидает `download_artifacts.py`.

## Структура проекта

| Путь | Назначение |
|---|---|
| `env.py` | Среда PandaPickCube (MuJoCo): reset/step, рендер камеры гриппера, privileged state |
| `model.py` | `BCPolicy` (ResNet-энкодер + MLP, image→action) и `RLPolicy` (MLP, state→action) |
| `teleop.py` | Ручное телеуправление с клавиатуры (сбор демонстраций) |
| `collect_data.py` | Автоматический сбор датасета опорной политикой |
| `train_bc.py` | Обучение BC-модели, логи в TensorBoard, чекпоинты |
| `inference.py` | Rollout-оценка BC/RL-моделей, Success Rate |
| `assets/` | MuJoCo-модель Panda (Menagerie) + сцена (стол, куб, целевая зона) |
| `checkpoints/rl_expert.pt` | Опорная политика по privileged state (источник демонстраций) |
| `dataset/`, `logs/` | Собранные данные и логи/чекпоинты обучения (не версионируются) |
| `environment/` | Dockerfile (GPU), Dockerfile.cpu, supervisord (Xvfb+VNC+noVNC) |
| `scripts/` | `run_container.sh`, `kill_container.sh`, `download_artifacts.py`, `distill_expert.py` |

## Опорная политика (`checkpoints/rl_expert.pt`)

Опорная политика работает по **privileged state** (точные координаты куба и цели,
состояние суставов) и служит источником качественных демонстраций. BC-модель
такого доступа не имеет — она учится только по изображению с камеры.

> Подготовка курса: `rl_expert.pt` получен дистилляцией детерминированного
> скриптового контроллера (`expert_scripted.py`, IK по privileged state) в `RLPolicy`
> через `scripts/distill_expert.py`. Студентам этот шаг проходить не нужно —
> чекпоинт уже в репозитории.

## Лицензия моделей

Меши и kinematics Franka Panda — из MuJoCo Menagerie (Apache License 2.0).


## Результаты практики №3 — Visual Behavior Cloning

### Цель

Реализовать полный пайплайн обучения и оценки визуомоторной политики Behavior Cloning (BC) для задачи захвата куба и перемещения его в целевую область в симуляторе MuJoCo.

### 1. Подготовка данных

В ходе практики выполнены:

- Ручной сбор демонстрационного эпизода с помощью `teleop.py`.
- Анализ структуры эпизодов (`observations`, `actions`, `success`) с помощью `visualize_episode.py`.
- Автоматический сбор демонстраций с использованием опорной RL-политики.
- Сохранение обучающих и оценочных данных в формате LeRobot.

Использованные датасеты:

| Датасет | Количество эпизодов | Назначение |
|---|---:|---|
| `train_1k` | 1 000 | Обучение BC 1K |
| `train_10k` | 10 000 | Обучение BC 10K |
| `eval` | 200 | Оценка качества предсказаний |

Датасет `train_1k` собран самостоятельно. Датасет `train_10k` получен из материалов курса.

Формат наблюдений — RGB-изображение `84 × 84 × 3`. Пространство действий — вектор из 8 значений: 7 управляющих воздействий на суставы манипулятора и 1 на захват.

### 2. Обучение моделей

В `train_bc.py` реализована функция `train_step`, включающая:

1. Обнуление градиентов.
2. Прямой проход модели.
3. Вычисление MSE loss.
4. Обратное распространение ошибки.
5. Обновление параметров оптимизатором.

Модель `bc_1k` обучена самостоятельно в Google Colab с использованием GPU.

Параметры обучения:

| Параметр | Значение |
|---|---|
| Архитектура | ResNet-18 + MLP |
| Количество эпох | 100 |
| Batch size | 64 |
| Learning rate | 0.0001 |
| Функция потерь | MSE |
| Оптимизация | Adam |

Для `bc_10k` использованы готовые чекпоинты и TensorBoard-логи из материалов курса.

### 3. Результаты обучения

| Метрика | BC 1K | BC 10K |
|---|---:|---:|
| Train loss, последняя эпоха | 0.001870 | 0.001719 |
| Лучший eval loss | 0.047826 | 0.018064 |
| Финальный eval loss | 0.047826 | 0.018183 |
| Эпоха лучшего чекпоинта | 100 | 97 |

Лучший eval loss модели BC 10K на **62.2% ниже**, чем у BC 1K.

### 4. Rollout-оценка

В `inference.py` реализован closed-loop цикл управления:

`observation → policy → action → environment → new observation`

Оценка выполнена в MuJoCo с использованием следующих параметров:

- Количество эпизодов: **50 для каждой политики**.
- Random seed: **999**.
- Устройство выполнения: **Google Colab GPU**.
- Используемые чекпоинты: `best.pt`.

#### Результаты

| Показатель | BC 1K | BC 10K | RL Expert |
|---|---:|---:|---:|
| Входные данные | RGB 84×84 | RGB 84×84 | Privileged state |
| Объём обучающих данных | 1 000 | 10 000 | N/A |
| Лучший eval loss | 0.047826 | 0.018064 | N/A |
| Финальный eval loss | 0.047826 | 0.018183 | N/A |
| Успешные эпизоды | 29/50 | 47/50 | 49/50 |
| **Success Rate** | **58.0%** | **94.0%** | **98.0%** |

#### Анализ неудачных эпизодов

| Причина неудачи | BC 1K | BC 10K | RL Expert |
|---|---:|---:|---:|
| Куб не поднят | 3 | 0 | 1 |
| Куб упал после подъёма | 18 | 1 | 0 |
| Цель не достигнута | 0 | 2 | 0 |
| **Всего неудач** | **21** | **3** | **1** |

### 5. Анализ результатов

1. Увеличение обучающего датасета с 1 000 до 10 000 эпизодов сопровождалось ростом Success Rate с **58% до 94%** — на 36 процентных пунктов.

2. Снижение eval loss у BC 10K сопровождалось повышением SR. Однако eval loss является open-loop метрикой и не гарантирует успешного управления в closed-loop режиме.

3. Основная причина неудач BC 1K — потеря куба после подъёма (18 случаев из 21). Это согласуется с проблемой накопления ошибок управления (*compounding error*).

4. BC 10K достигла SR 94%, уступив RL-эксперту на 4 процентных пункта.

5. Прямое сравнение RL и BC ограничено различиями во входных наблюдениях: RL-эксперт использует privileged state, тогда как BC-модели работают по изображениям.

### 6. Ограничения

- Оценка проведена в симуляции MuJoCo, без проверки на физическом роботе.
- Каждая политика оценивалась на 50 эпизодах с одним фиксированным seed.
- Distribution shift и накопление ошибок остаются ограничениями Behavior Cloning.
- Методы DAgger, Diffusion Policy и ACT в рамках данной практики не реализовывались.
- Перенос на реального робота потребует решения задачи sim-to-real transfer.

### 7. Итог

В рамках практики реализован и проверен полный пайплайн Visual Behavior Cloning:

**Сбор демонстраций → формирование датасета → обучение политики → анализ eval loss → closed-loop rollout → оценка Success Rate.**

Лучший результат среди визуомоторных моделей показала **BC 10K — 94% успешных эпизодов** против 58% у BC 1K.

Эксперимент продемонстрировал влияние объёма обучающих данных на качество управления и необходимость проверки BC-политик в closed-loop режиме, поскольку офлайн-метрики не полностью отражают поведение модели в среде.
