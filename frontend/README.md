# Co-STORM Frontend (Next.js)

Quick start:

1. Start the FastAPI backend:
   ```bash
   ./scripts/run_backend.sh
   # or manually:
   python backend/run_costorm_api.py
   ```

2. Start the Next.js frontend:
   ```bash
   ./scripts/run_frontend.sh
   # or manually:
   cd frontend
   npm install
   npm run dev
   ```

To point at a different backend, set `NEXT_PUBLIC_API_BASE` (default: `http://localhost:8000`).