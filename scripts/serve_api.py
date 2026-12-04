"""
Start the ClearFlag API on your laptop.

  pip install -r requirements.txt
  python scripts/serve_api.py --model-dir outputs

Then open http://localhost:8000 (demo page) or http://localhost:8000/docs (all endpoints).
The phone app on the same Wi-Fi uses http://<your laptop's IP>:8000.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="outputs",
                   help="folder with model.txt, model_meta.json, calibration.json, ...")
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from your phone")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    import uvicorn

    from clearflag.api import create_app

    app = create_app(args.model_dir)
    h = app.state.scorer
    print(f"Loaded model with {len(h.cols)} clues, {len(h.payments):,} stored payments, "
          f"{len(h.demo):,} live-demo payments")
    print(f"Open http://localhost:{args.port}  (API list: /docs)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
