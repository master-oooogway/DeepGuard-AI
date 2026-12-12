#!/usr/bin/env bash
set -e
export DJANGO_SETTINGS_MODULE=config.production
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
cd backend
python manage.py migrate --noinput
python manage.py collectstatic --noinput
exec gunicorn config.wsgi:application --bind "0.0.0.0:${PORT:-8000}" --workers 1 --threads 1 --timeout 180 --max-requests 1 --access-logfile - --error-logfile -
