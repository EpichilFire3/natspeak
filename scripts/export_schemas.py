"""Write JSON schemas for the exported contracts. Run after any contract change."""

import json
from pathlib import Path

import natspeak.contracts.models as m

OUT = Path(m.__file__).parent / "schemas"


def render() -> dict[str, str]:
    return {
        f"{c.__name__}.json": json.dumps(c.model_json_schema(), indent=2, sort_keys=True) + "\n"
        for c in m.EXPORTED
    }


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, body in render().items():
        (OUT / name).write_text(body)
