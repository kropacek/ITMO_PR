#!/bin/bash
# Запуск проекта в контейнере с ROS 2 Jazzy.
#
#   docker/run.sh                    запустить сортировку: мост с MuJoCo, зрение, логика
#   docker/run.sh --rebuild          пересобрать без кеша и запустить сортировку
#   docker/run.sh bash               открыть терминал в контейнере
#   docker/run.sh ros2 topic list    выполнить любую команду ROS 2
#
# Во второй терминал того же контейнера: docker exec -it sortbot /entrypoint.sh bash
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=sortbot-ros:jazzy

if [[ ${1:-} == --rebuild ]]; then
    shift
    docker build --progress=plain --no-cache -t "$IMAGE" "$REPO/docker"
elif ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build --progress=plain -t "$IMAGE" "$REPO/docker"
fi

if [ $# -eq 0 ]; then
    set -- ros2 launch sortbot_ros sorting.launch.py
fi

# --init: чтобы Ctrl+C и остановка контейнера доходили до узлов.
# Папка проекта подключается только для чтения; картинки примеров пишутся внутрь контейнера.
FLAGS=(--rm --init --name sortbot -v "$REPO:/repo:ro" -e SORTBOT_OUT=/tmp/sortbot_out)
[ -t 0 ] && FLAGS+=(-it)
# Видеокарта для рендера камеры. Без неё MuJoCo рендерит на процессоре, медленнее.
[ -e /dev/dri ] && FLAGS+=(--device /dev/dri)

exec docker run "${FLAGS[@]}" "$IMAGE" "$@"
