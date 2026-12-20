import json
import urllib.request


class EncoderClient:
    def __init__(self, url):
        if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("Encoder must be an explicitly configured local service")
        self.url = url

    def encode_one(self, text):
        request = urllib.request.Request(self.url, data=json.dumps({"texts": [text], "kind": "query"}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)["embeddings"][0]
