"""Run the exporter with explicit, private site-local settings."""
import argparse
import json
from pathlib import Path
import sys
from export_model import export

if __name__ == "__main__":
    values = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    required = {"checkpoint", "pool", "nodes", "reference", "vocabulary", "taxonomy_asset",
                "cooccurrence_asset", "cooccurrence_corpus", "output", "taxonomy_source"}
    if set(values) != required or not all(isinstance(value, str) and value for value in values.values()):
        raise ValueError("export settings must contain exactly the documented nonempty arguments")
    export(argparse.Namespace(**values))
