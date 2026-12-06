import json
from pathlib import Path
from logicfoundry.app import create
from logicfoundry.contracts import ModelDefinition


def main():
    out = Path("schemas")
    out.mkdir(exist_ok=True)
    for name in ("control", "runtime", "all"):
        (out / (name + ".openapi.json")).write_text(
            json.dumps(create(name).openapi(), indent=2, sort_keys=True) + "\n"
        )
    (out / "model.schema.json").write_text(
        json.dumps(ModelDefinition.model_json_schema(), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
