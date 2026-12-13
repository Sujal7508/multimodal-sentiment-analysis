import os

# Must be set before the app is imported.
os.environ.setdefault("MODEL_BACKEND", "mock")
os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")
os.environ["OPENAI_API_KEY"] = ""

import io  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), color=(200, 150, 100)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", (i * 50) % 3000) for i in range(16000)))
    return buf.getvalue()
