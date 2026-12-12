#!/usr/bin/env bash
set -e
export DJANGO_SETTINGS_MODULE=config.production
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
cd backend
python manage.py migrate --noinput
python manage.py collectstatic --noinput
exec gunicorn config.wsgi:application --bind "0.0.0.0:${PORT:-8000}" --workers 1 --threads 1 --timeout 180
