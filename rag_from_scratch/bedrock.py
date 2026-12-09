"""Optional Bedrock adapters. Nothing here is used by the demo, the
eval, or any test — these exist so the same pipeline can be pointed at
a hosted model without changing its shape.

Both adapters import ``boto3`` lazily inside the constructor, so this
module can be imported on a machine with no AWS SDK installed, and
neither adapter is constructed unless you do it yourself. If AWS
credentials are not configured, constructing one raises a clear error
instead of failing halfway through a call.
"""

from __future__ import annotations

import numpy as np


class BedrockEmbedder:
    """Embeddings via Amazon Bedrock (e.g. Titan Embeddings).

    Only used if you construct it yourself. Requires ``boto3`` and AWS
    credentials; raises ``RuntimeError`` with a plain explanation if
    either is missing.
    """

    def __init__(self, model_id: str = "amazon.titan-embed-text-v2:0") -> None:
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - needs boto3 installed
            raise RuntimeError(
                "BedrockEmbedder needs boto3 installed (`pip install boto3`) "
                "and AWS credentials configured. It is optional: the default "
                "TfidfEmbedder runs fully offline."
            ) from exc
        self.model_id = model_id
        self._client = boto3.client("bedrock-runtime")
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("BedrockEmbedder dim is unknown until embed() is called")
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        import json

        vectors = []
        for text in texts:
            response = self._client.invoke_model(
                modelId=self.model_id,
                body=json.dumps({"inputText": text}),
            )
            embedding = json.loads(response["body"].read())["embedding"]
            vectors.append(embedding)
        array = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        array /= norms
        self._dim = array.shape[1]
        return array


class BedrockLLM:
    """Text generation via a Bedrock-hosted model (e.g. Claude).

    Only used if you construct it yourself. Requires ``boto3`` and AWS
    credentials. The demo and tests use FakeLLM instead.
    """

    def __init__(self, model_id: str = "anthropic.claude-3-haiku-20240307-v1:0") -> None:
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover - needs boto3 installed
            raise RuntimeError(
                "BedrockLLM needs boto3 installed (`pip install boto3`) and "
                "AWS credentials configured. It is optional: the default "
                "FakeLLM runs fully offline."
            ) from exc
        self.model_id = model_id
        self.model_name = f"bedrock:{model_id}"
        self._client = boto3.client("bedrock-runtime")

    def generate(self, question: str, context: str) -> str:
        import json

        prompt = (
            "Answer the question using only the context below. "
            "If the context does not contain the answer, say so.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
        response = self._client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ),
        )
        payload = json.loads(response["body"].read())
        return "".join(block["text"] for block in payload["content"] if block["type"] == "text")
