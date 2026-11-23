#!/bin/sh
set -e
cd /app
# small runtime models are trained from the seeded synthetic generator on first start
if [ ! -f models/risk_xgb.json ]; then python scripts/train_models.py; fi
# seed the mock ERP + sample inbox and push sample invoices through the pipeline once
if [ "${DEMO_SEED:-1}" = "1" ] && [ ! -f data/.demo_seeded ]; then
  python scripts/demo.py --n "${DEMO_N:-40}" && touch data/.demo_seeded
fi
exec uvicorn invoiceiq.api.main:app --host 0.0.0.0 --port 8000
