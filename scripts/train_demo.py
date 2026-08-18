from __future__ import annotations

from graph_fraud_detection.cli import main


if __name__ == "__main__":
    main(["--generate-synthetic", "--output-dir", "artifacts/demo"])
