from pathlib import Path
import yaml
def load_config():
    path = Path("config/config.yaml")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config
load_config()