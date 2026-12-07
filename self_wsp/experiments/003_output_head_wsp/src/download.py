import concurrent.futures
import json
import shutil
import urllib.request
from pathlib import Path


def fetch(arg):
    k, s, r, path = arg
    dest = Path(k + "-" + s + ".parquet")
    if dest.exists():
        return
    url = "https://huggingface.co/datasets/" + r["repo"] + "/resolve/" + r["revision"] + "/" + path
    try:
        with urllib.request.urlopen(url, timeout=150) as src, dest.with_suffix(".tmp").open("wb") as out:
            shutil.copyfileobj(src, out)
        dest.with_suffix(".tmp").rename(dest)
        print(dest, dest.stat().st_size, flush=True)
    except Exception as e:
        print(k, s, e, flush=True)
        raise


if __name__ == "__main__":
    m = json.loads(Path(__file__).with_name("sources.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [(k, s, r, p) for k, r in m.items() for s, p in r["files"].items()]))
